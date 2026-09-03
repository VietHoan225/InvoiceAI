from copy import deepcopy

import pytest

from invoice_ai.data.alignment import AlignmentConflictError, AlignmentStatus
from invoice_ai.data.preprocessing import BIO_LABELS, preprocess_sroie_record


def make_record() -> dict[str, object]:
    return {
        "key": "synthetic-1",
        "words": [
            "TOTAL: 12.34",
            "Items",
            "2026/09/02",
            "1 Main Street",
            "Example Store",
        ],
        "bboxes": [
            [0, 50, 100, 60],
            [0, 40, 40, 50],
            [0, 30, 80, 40],
            [0, 20, 120, 30],
            [0, 10, 100, 20],
        ],
        "entities": {
            "company": "Example Store",
            "address": "1 Main Street",
            "date": "2026-09-02",
            "total": "12.34",
        },
    }


def test_preprocessing_assigns_correct_bio_and_o_labels() -> None:
    processed = preprocess_sroie_record(make_record())

    assert [word.text for word in processed.words] == [
        "Example",
        "Store",
        "1",
        "Main",
        "Street",
        "2026/09/02",
        "Items",
        "TOTAL:",
        "12.34",
    ]
    assert processed.labels == (
        "B-COMPANY",
        "I-COMPANY",
        "B-ADDRESS",
        "I-ADDRESS",
        "I-ADDRESS",
        "B-DATE",
        "O",
        "O",
        "B-TOTAL",
    )
    assert set(processed.labels).issubset(BIO_LABELS)


def test_preprocessing_emits_one_audit_for_each_field() -> None:
    processed = preprocess_sroie_record(make_record())

    assert [alignment.field for alignment in processed.alignments] == [
        "company",
        "address",
        "date",
        "total",
    ]
    assert all(
        alignment.status is AlignmentStatus.MATCHED
        for alignment in processed.alignments
    )


def test_unresolved_alignment_is_audited_and_not_labeled() -> None:
    record = make_record()
    record["words"] = [*record["words"], "12.34"]
    record["bboxes"] = [*record["bboxes"], [0, 70, 50, 80]]

    processed = preprocess_sroie_record(record)
    total_audit = processed.alignments[3]

    assert total_audit.status is AlignmentStatus.AMBIGUOUS
    assert len(total_audit.candidates) == 2
    assert "B-TOTAL" not in processed.labels
    assert processed.labels[-1] == "O"


def test_conflicting_field_spans_fail_loudly() -> None:
    record = {
        "key": "conflict",
        "words": ["SAME"],
        "bboxes": [[0, 0, 40, 10]],
        "entities": {
            "company": "SAME",
            "address": "SAME",
            "date": "missing date",
            "total": "missing total",
        },
    }

    with pytest.raises(AlignmentConflictError, match="company.*overlaps.*address"):
        preprocess_sroie_record(record)


def test_empty_ocr_returns_empty_labels_and_explicit_unmatched_audits() -> None:
    record = {
        "key": "empty",
        "words": [],
        "bboxes": [],
        "entities": {
            "company": "Company",
            "address": "Address",
            "date": "2026-09-02",
            "total": "1.00",
        },
    }

    processed = preprocess_sroie_record(record)

    assert processed.words == ()
    assert processed.labels == ()
    assert [alignment.status for alignment in processed.alignments] == [
        AlignmentStatus.UNMATCHED,
        AlignmentStatus.UNMATCHED,
        AlignmentStatus.UNMATCHED,
        AlignmentStatus.UNMATCHED,
    ]


def test_processed_output_is_deterministic_and_serializable() -> None:
    record = make_record()

    first = preprocess_sroie_record(deepcopy(record))
    second = preprocess_sroie_record(deepcopy(record))

    assert first == second
    assert first.to_dict() == second.to_dict()
    assert first.to_dict()["alignments"][0]["method"] == "strict_normalized"
