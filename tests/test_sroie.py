import pytest

from invoice_ai.data.sroie import (
    OcrNormalizationError,
    build_lexical_words,
    normalize_ocr_regions,
)


def test_reading_order_is_top_to_bottom_then_left_to_right() -> None:
    regions = normalize_ocr_regions(
        ["bottom", "right", "left"],
        [[0, 30, 50, 40], [60, 10, 100, 20], [0, 10, 50, 20]],
    )

    assert [region.text for region in regions] == ["left", "right", "bottom"]
    assert [region.source_index for region in regions] == [2, 1, 0]


def test_single_word_region_preserves_text_box_and_provenance() -> None:
    words = build_lexical_words(["STORE"], [[10, 20, 60, 40]])

    assert len(words) == 1
    assert words[0].text == "STORE"
    assert words[0].box == (10, 20, 60, 40)
    assert words[0].source_region_index == 0
    assert words[0].source_region_text == "STORE"
    assert words[0].source_region_box == (10, 20, 60, 40)
    assert words[0].source_character_span == (0, 5)


def test_multi_word_region_splits_on_whitespace_with_character_sub_boxes() -> None:
    words = build_lexical_words(["AB CD"], [[0, 5, 50, 15]])

    assert [word.text for word in words] == ["AB", "CD"]
    assert [word.box for word in words] == [(0, 5, 20, 15), (30, 5, 50, 15)]
    assert [word.source_character_span for word in words] == [(0, 2), (3, 5)]
    assert [word.source_region_index for word in words] == [0, 0]


def test_empty_ocr_input_produces_empty_lexical_sequence() -> None:
    assert build_lexical_words([], []) == ()


@pytest.mark.parametrize(
    ("texts", "boxes", "message"),
    [
        (["bad"], [[20, 0, 10, 5]], "ordered axis-aligned"),
        (["bad"], [[0, -1, 10, 5]], "non-negative"),
        (["bad"], [[0, 1, 10]], "four coordinates"),
        (["bad"], [[0, True, 10, 5]], "integers"),
        (["bad"], [], "equal lengths"),
    ],
)
def test_malformed_boxes_or_pairing_fail(
    texts: list[str],
    boxes: list[list[int]],
    message: str,
) -> None:
    with pytest.raises(OcrNormalizationError, match=message):
        build_lexical_words(texts, boxes)


def test_ocr_conversion_is_deterministic() -> None:
    texts = ["SECOND LINE", "FIRST LINE"]
    boxes = [[0, 20, 110, 30], [0, 0, 100, 10]]

    first = build_lexical_words(texts, boxes)
    second = build_lexical_words(texts, boxes)

    assert first == second
    assert [word.to_dict() for word in first] == [word.to_dict() for word in second]
