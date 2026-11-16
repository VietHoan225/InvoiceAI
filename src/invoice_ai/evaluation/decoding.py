"""Turn token probabilities into word labels, entity spans, and one value per field."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from invoice_ai.data.alignment import ENTITY_FIELDS, normalize_for_matching
from invoice_ai.evaluation.errors import EvaluationError
from invoice_ai.modeling import IGNORE_INDEX, LABEL2ID, LABELS, ModelInputWindow

WordProbabilities = tuple[float, ...]


@dataclass(frozen=True, slots=True)
class EntitySpan:
    """A run of consecutive words labeled as one field."""

    field: str
    word_start: int
    word_end: int
    text: str
    score: float

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation."""

        return {
            "field": self.field,
            "score": round(self.score, 6),
            "text": self.text,
            "word_end": self.word_end,
            "word_start": self.word_start,
        }


def word_probabilities(
    windows: Sequence[ModelInputWindow],
    probabilities: Sequence[Sequence[Sequence[float]]],
    word_count: int,
) -> list[WordProbabilities | None]:
    """Average the label probabilities of each word's first-subword token over its windows."""

    if len(windows) != len(probabilities):
        raise EvaluationError("Every window needs exactly one probability matrix.")
    sums: list[list[float] | None] = [None] * word_count
    counts = [0] * word_count
    for window, rows in zip(windows, probabilities, strict=True):
        if len(rows) != len(window.input_ids):
            raise EvaluationError("Probability rows must match the window token count.")
        for position, word_index in enumerate(window.metadata.source_word_indices):
            if word_index is None or window.labels[position] == IGNORE_INDEX:
                continue
            if not 0 <= word_index < word_count:
                raise EvaluationError(f"Window refers to unknown word index {word_index}.")
            row = rows[position]
            if len(row) != len(LABELS):
                raise EvaluationError(f"Expected {len(LABELS)} probabilities per token.")
            total = sums[word_index]
            if total is None:
                sums[word_index] = list(row)
            else:
                sums[word_index] = [a + b for a, b in zip(total, row, strict=True)]
            counts[word_index] += 1
    return [
        None if total is None else tuple(value / counts[index] for value in total)
        for index, total in enumerate(sums)
    ]


def labels_from_probabilities(probabilities: Sequence[WordProbabilities | None]) -> list[str]:
    """Pick the most probable label per word; words the model never saw stay ``O``."""

    labels: list[str] = []
    for row in probabilities:
        if row is None:
            labels.append("O")
        else:
            labels.append(LABELS[max(range(len(row)), key=row.__getitem__)])
    return labels


def extract_spans(
    labels: Sequence[str],
    texts: Sequence[str],
    probabilities: Sequence[WordProbabilities | None] | None = None,
) -> list[EntitySpan]:
    """Group BIO labels into spans; an ``I-`` after another field starts a new span."""

    if len(labels) != len(texts):
        raise EvaluationError("Labels and word texts must have equal lengths.")
    runs: list[tuple[str, int, int]] = []
    for index, label in enumerate(labels):
        if label == "O":
            continue
        if label not in LABEL2ID:
            raise EvaluationError(f"Unknown label '{label}'.")
        prefix, field = label.split("-", 1)
        field = field.lower()
        if prefix == "I" and runs and runs[-1][0] == field and runs[-1][2] == index:
            runs[-1] = (field, runs[-1][1], index + 1)
        else:
            runs.append((field, index, index + 1))
    spans: list[EntitySpan] = []
    for field, start, end in runs:
        score = 1.0
        if probabilities is not None:
            values = [
                (probabilities[index][LABEL2ID[labels[index]]] if probabilities[index] else 0.0)
                for index in range(start, end)
            ]
            score = sum(values) / len(values)
        spans.append(EntitySpan(field, start, end, " ".join(texts[start:end]), score))
    return spans


def select_value(spans: Sequence[EntitySpan], field: str) -> EntitySpan | None:
    """Choose one span for a field: the string found most often, then the most confident.

    Receipts often print an amount or date several times, so repeated identical strings
    win over a single confident outlier.
    """

    if field not in ENTITY_FIELDS:
        raise EvaluationError(f"Unknown field '{field}'.")
    groups: dict[str, list[EntitySpan]] = {}
    for span in spans:
        if span.field == field:
            groups.setdefault(normalize_for_matching(span.text), []).append(span)
    if not groups:
        return None
    best = max(groups.values(), key=lambda group: (len(group), max(s.score for s in group)))
    return max(best, key=lambda span: span.score)
