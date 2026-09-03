import pytest

from invoice_ai.data.alignment import (
    AlignmentStatus,
    align_entity,
    normalize_for_matching,
)
from invoice_ai.data.sroie import LexicalWord, build_lexical_words


def make_words(*texts: str) -> tuple[LexicalWord, ...]:
    boxes = [[index * 20, 0, index * 20 + 15, 10] for index in range(len(texts))]
    return build_lexical_words(list(texts), boxes)


def test_punctuation_and_case_normalization() -> None:
    assert normalize_for_matching(" ACME, Sdn. Bhd. ") == "acmesdnbhd"
    result = align_entity("company", "Acme Sdn Bhd", make_words("ACME,", "SDN.", "BHD."))

    assert result.status is AlignmentStatus.MATCHED
    assert result.matched_candidate is not None
    assert (result.matched_candidate.word_start, result.matched_candidate.word_end) == (0, 3)


def test_whitespace_normalization() -> None:
    result = align_entity("address", "1   Main\nRoad", make_words("1", "Main", "Road"))

    assert result.status is AlignmentStatus.MATCHED
    assert result.normalized_entity == "1mainroad"


def test_company_alignment_across_words() -> None:
    result = align_entity("company", "Example Store", make_words("Example", "Store", "Receipt"))

    assert result.status is AlignmentStatus.MATCHED
    assert result.candidates[0].ocr_text == "Example Store"


def test_multiline_address_alignment() -> None:
    words = build_lexical_words(
        ["Second Floor", "12 Main Road"],
        [[0, 20, 100, 30], [0, 10, 100, 20]],
    )

    result = align_entity("address", "12 Main Road\nSecond Floor", words)

    assert result.status is AlignmentStatus.MATCHED
    assert (result.candidates[0].word_start, result.candidates[0].word_end) == (0, 5)


@pytest.mark.parametrize(
    ("field", "entity", "ocr"),
    [
        ("date", "2026-09-02", ("DATE:", "2026/09/02")),
        ("total", "12.34", ("TOTAL", "RM", "12.34")),
    ],
)
def test_date_and_total_alignment(field: str, entity: str, ocr: tuple[str, ...]) -> None:
    result = align_entity(field, entity, make_words(*ocr))

    assert result.status is AlignmentStatus.MATCHED
    assert result.candidates[0].word_end == len(ocr)


@pytest.mark.parametrize(
    ("field", "entity", "ocr"),
    [
        ("total", "12.34", ("SUBTOTAL", "12.34", "TOTAL", "12.34")),
        ("date", "2026-09-02", ("2026/09/02", "PRINTED", "2026-09-02")),
    ],
)
def test_repeated_candidate_is_ambiguous(
    field: str,
    entity: str,
    ocr: tuple[str, ...],
) -> None:
    result = align_entity(field, entity, make_words(*ocr))

    assert result.status is AlignmentStatus.AMBIGUOUS
    assert result.matched_candidate is None
    assert len(result.candidates) == 2


def test_unmatched_field_has_explicit_empty_audit_candidates() -> None:
    result = align_entity("company", "Missing Shop", make_words("Other", "Receipt"))

    assert result.status is AlignmentStatus.UNMATCHED
    assert result.candidates == ()
    assert result.to_dict()["status"] == "unmatched"


def test_entity_can_span_multiple_source_regions() -> None:
    words = build_lexical_words(
        ["Example", "Trading Company"],
        [[0, 0, 50, 10], [60, 0, 160, 10]],
    )

    result = align_entity("company", "Example Trading Company", words)

    assert result.status is AlignmentStatus.MATCHED
    assert result.candidates[0].word_end == 3
    assert {word.source_region_index for word in words} == {0, 1}


def test_match_requires_complete_lexical_word_boundaries() -> None:
    result = align_entity("company", "art", make_words("Mart"))

    assert result.status is AlignmentStatus.UNMATCHED


def test_empty_ocr_is_reported_as_unmatched() -> None:
    result = align_entity("total", "1.00", ())

    assert result.status is AlignmentStatus.UNMATCHED
