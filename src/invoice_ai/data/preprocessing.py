"""Milestone 3 composition of OCR normalization, alignment, and BIO labels."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from invoice_ai.data.alignment import (
    ENTITY_FIELDS,
    AlignmentStatus,
    FieldAlignment,
    align_entities,
    validate_non_overlapping_alignments,
)
from invoice_ai.data.sroie import LexicalWord, OcrNormalizationError, build_lexical_words

BIO_LABELS = (
    "O",
    "B-COMPANY",
    "I-COMPANY",
    "B-ADDRESS",
    "I-ADDRESS",
    "B-DATE",
    "I-DATE",
    "B-TOTAL",
    "I-TOTAL",
)


@dataclass(frozen=True, slots=True)
class ProcessedSroieRecord:
    """Deterministic word-level OCR record with labels and alignment audits."""

    key: str
    words: tuple[LexicalWord, ...]
    labels: tuple[str, ...]
    alignments: tuple[FieldAlignment, ...]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable audit representation."""

        return {
            "key": self.key,
            "words": [word.to_dict() for word in self.words],
            "labels": list(self.labels),
            "alignments": [alignment.to_dict() for alignment in self.alignments],
        }


def assign_bio_labels(
    word_count: int,
    alignments: Sequence[FieldAlignment],
) -> tuple[str, ...]:
    """Assign BIO labels to every occurrence of each found entity.

    A uniquely matched field is labeled first; two of them must not overlap. The extra
    occurrences of an ambiguous field (the same amount or date printed more than once)
    are then labeled in field and reading order, and an occurrence that would reuse
    already labeled words is skipped rather than raising an error.
    """

    if isinstance(word_count, bool) or not isinstance(word_count, int) or word_count < 0:
        raise ValueError("word_count must be a non-negative integer.")
    validate_non_overlapping_alignments(alignments)

    labels = ["O"] * word_count
    claimed: set[int] = set()
    ordered = [a for a in alignments if a.status is AlignmentStatus.MATCHED] + [
        a for a in alignments if a.status is AlignmentStatus.AMBIGUOUS
    ]
    for alignment in ordered:
        field_label = alignment.field.upper()
        for candidate in alignment.labeled_candidates:
            if candidate.word_start < 0 or candidate.word_end > word_count:
                raise ValueError(
                    f"Alignment for '{alignment.field}' falls outside the OCR word sequence."
                )
            span = range(candidate.word_start, candidate.word_end)
            if alignment.status is AlignmentStatus.AMBIGUOUS and claimed.intersection(span):
                continue
            claimed.update(span)
            labels[candidate.word_start] = f"B-{field_label}"
            for word_index in range(candidate.word_start + 1, candidate.word_end):
                labels[word_index] = f"I-{field_label}"

    unknown = set(labels).difference(BIO_LABELS)
    if unknown:
        raise ValueError(f"Generated labels outside the approved vocabulary: {sorted(unknown)}.")
    return tuple(labels)


def preprocess_sroie_record(record: Mapping[str, Any]) -> ProcessedSroieRecord:
    """Convert one raw SROIE mapping into a lexical BIO record and audit."""

    if not isinstance(record, Mapping):
        raise OcrNormalizationError("SROIE record must be a mapping.")
    key = record.get("key")
    if not isinstance(key, str) or not key.strip():
        raise OcrNormalizationError("SROIE record key must be a non-empty string.")
    texts = record.get("words")
    boxes = record.get("bboxes")
    entities = record.get("entities")
    if not _is_sequence(texts):
        raise OcrNormalizationError("SROIE record words must be a sequence.")
    if not _is_sequence(boxes):
        raise OcrNormalizationError("SROIE record bboxes must be a sequence.")
    if not isinstance(entities, Mapping):
        raise OcrNormalizationError("SROIE record entities must be a mapping.")

    lexical_words = build_lexical_words(texts, boxes)
    entity_values: dict[str, str] = {}
    for field in ENTITY_FIELDS:
        value = entities.get(field)
        if not isinstance(value, str):
            raise OcrNormalizationError(f"SROIE entity '{field}' must be a string.")
        entity_values[field] = value
    alignments = align_entities(entity_values, lexical_words)
    labels = assign_bio_labels(len(lexical_words), alignments)
    return ProcessedSroieRecord(
        key=key,
        words=lexical_words,
        labels=labels,
        alignments=alignments,
    )


def _is_sequence(value: object) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray))
