"""Span-level and exact-match field metrics for SROIE Task 3."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from invoice_ai.data.alignment import ENTITY_FIELDS, normalize_for_matching
from invoice_ai.evaluation.decoding import EntitySpan
from invoice_ai.evaluation.errors import EvaluationError

PRIMARY_METRIC = "field_exact_match_f1"


@dataclass(frozen=True, slots=True)
class ReceiptEvaluation:
    """Everything the metrics need about one receipt."""

    document_id: str
    gold_spans: tuple[EntitySpan, ...]
    predicted_spans: tuple[EntitySpan, ...]
    gold_values: Mapping[str, str]
    predicted_values: Mapping[str, EntitySpan | None]
    recoverable: Mapping[str, bool]


def precision_recall_f1(correct: int, predicted: int, gold: int) -> dict[str, float | int]:
    """Return precision, recall, F1, and the counts behind them."""

    precision = correct / predicted if predicted else 0.0
    recall = correct / gold if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "correct": correct,
        "f1": f1,
        "gold": gold,
        "precision": precision,
        "predicted": predicted,
        "recall": recall,
    }


def _with_micro(per_field: dict[str, dict[str, Any]]) -> dict[str, Any]:
    micro = precision_recall_f1(
        sum(int(v["correct"]) for v in per_field.values()),
        sum(int(v["predicted"]) for v in per_field.values()),
        sum(int(v["gold"]) for v in per_field.values()),
    )
    macro_f1 = sum(float(v["f1"]) for v in per_field.values()) / len(per_field)
    return {**per_field, "macro_f1": macro_f1, "micro": micro}


def span_metrics(receipts: Sequence[ReceiptEvaluation]) -> dict[str, Any]:
    """Entity-level F1: a predicted span counts only if its words match a gold span exactly."""

    per_field: dict[str, dict[str, Any]] = {}
    for field in ENTITY_FIELDS:
        correct = predicted = gold = 0
        for receipt in receipts:
            gold_keys = {(s.word_start, s.word_end) for s in receipt.gold_spans if s.field == field}
            predicted_keys = {
                (s.word_start, s.word_end) for s in receipt.predicted_spans if s.field == field
            }
            correct += len(gold_keys & predicted_keys)
            predicted += len(predicted_keys)
            gold += len(gold_keys)
        per_field[field] = precision_recall_f1(correct, predicted, gold)
    return _with_micro(per_field)


def field_exact_match_metrics(receipts: Sequence[ReceiptEvaluation]) -> dict[str, Any]:
    """SROIE-style scoring: one extracted string per field must equal the answer.

    Strings are compared after the same normalization used for alignment. ``recoverable``
    counts the answers that exist in the OCR text at all, which is the ceiling for any model.
    """

    per_field: dict[str, dict[str, Any]] = {}
    for field in ENTITY_FIELDS:
        correct = predicted = gold = recoverable = correct_recoverable = 0
        for receipt in receipts:
            answer = normalize_for_matching(receipt.gold_values[field])
            span = receipt.predicted_values[field]
            gold += 1
            is_recoverable = bool(receipt.recoverable[field])
            recoverable += is_recoverable
            if span is None:
                continue
            predicted += 1
            if normalize_for_matching(span.text) == answer:
                correct += 1
                correct_recoverable += is_recoverable
        per_field[field] = {
            **precision_recall_f1(correct, predicted, gold),
            "recoverable": recoverable,
            "recoverable_ratio": recoverable / gold if gold else 0.0,
            "recall_of_recoverable": correct_recoverable / recoverable if recoverable else 0.0,
        }
    return _with_micro(per_field)


def evaluate_receipts(receipts: Sequence[ReceiptEvaluation]) -> dict[str, Any]:
    """Compute every metric and name the primary one."""

    if not receipts:
        raise EvaluationError("There are no receipts to evaluate.")
    exact = field_exact_match_metrics(receipts)
    return {
        "field_exact_match": exact,
        "primary_metric": {"name": PRIMARY_METRIC, "value": exact["micro"]["f1"]},
        "receipt_count": len(receipts),
        "span": span_metrics(receipts),
    }
