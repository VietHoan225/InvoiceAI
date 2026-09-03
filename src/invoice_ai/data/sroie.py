"""Deterministic conversion of SROIE OCR regions into lexical words."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Integral

Box = tuple[int, int, int, int]

_LEXICAL_WORD_PATTERN = re.compile(r"\S+")


class OcrNormalizationError(ValueError):
    """Raised when raw OCR regions cannot be normalized safely."""


@dataclass(frozen=True, slots=True)
class OcrRegion:
    """One source OCR region with a canonical axis-aligned box."""

    source_index: int
    text: str
    box: Box


@dataclass(frozen=True, slots=True)
class LexicalWord:
    """One lexical OCR word and its complete source-region provenance."""

    index: int
    text: str
    box: Box
    source_region_index: int
    source_region_text: str
    source_region_box: Box
    source_character_span: tuple[int, int]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable audit representation."""

        return {
            "index": self.index,
            "text": self.text,
            "box": list(self.box),
            "source_region_index": self.source_region_index,
            "source_region_text": self.source_region_text,
            "source_region_box": list(self.source_region_box),
            "source_character_span": list(self.source_character_span),
        }


def normalize_box(value: Sequence[int], *, context: str = "box") -> Box:
    """Validate and return one canonical ``(x0, y0, x1, y1)`` box."""

    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise OcrNormalizationError(f"{context} must be a sequence of four integers.")
    if len(value) != 4:
        raise OcrNormalizationError(f"{context} must contain four coordinates.")
    if any(
        isinstance(coordinate, bool) or not isinstance(coordinate, Integral)
        for coordinate in value
    ):
        raise OcrNormalizationError(f"{context} coordinates must be integers.")

    x0, y0, x1, y1 = (int(coordinate) for coordinate in value)
    if min(x0, y0, x1, y1) < 0:
        raise OcrNormalizationError(f"{context} coordinates must be non-negative.")
    if x0 > x1 or y0 > y1:
        raise OcrNormalizationError(
            f"{context} must use ordered axis-aligned coordinates [x0, y0, x1, y1]."
        )
    return x0, y0, x1, y1


def normalize_ocr_regions(
    texts: Sequence[str],
    boxes: Sequence[Sequence[int]],
) -> tuple[OcrRegion, ...]:
    """Validate paired raw OCR values and establish deterministic reading order.

    Reading order is ascending top edge, then left edge, bottom edge, right edge,
    and finally original source index as a stable tie-breaker.
    """

    if isinstance(texts, (str, bytes, bytearray)) or not isinstance(texts, Sequence):
        raise OcrNormalizationError("OCR texts must be a sequence.")
    if isinstance(boxes, (str, bytes, bytearray)) or not isinstance(boxes, Sequence):
        raise OcrNormalizationError("OCR boxes must be a sequence.")
    if len(texts) != len(boxes):
        raise OcrNormalizationError(
            f"OCR texts and boxes must have equal lengths ({len(texts)} != {len(boxes)})."
        )

    regions: list[OcrRegion] = []
    for source_index, (text, box) in enumerate(zip(texts, boxes, strict=True)):
        if not isinstance(text, str) or not text.strip():
            raise OcrNormalizationError(
                f"OCR text at source region {source_index} must be a non-empty string."
            )
        regions.append(
            OcrRegion(
                source_index=source_index,
                text=text,
                box=normalize_box(box, context=f"OCR box at source region {source_index}"),
            )
        )

    return tuple(
        sorted(
            regions,
            key=lambda region: (
                region.box[1],
                region.box[0],
                region.box[3],
                region.box[2],
                region.source_index,
            ),
        )
    )


def split_ocr_region(
    region: OcrRegion,
    *,
    first_word_index: int = 0,
) -> tuple[LexicalWord, ...]:
    """Split one region on whitespace and approximate horizontal word sub-boxes."""

    matches = tuple(_LEXICAL_WORD_PATTERN.finditer(region.text))
    if not matches:
        raise OcrNormalizationError(
            f"OCR text at source region {region.source_index} has no lexical words."
        )

    words: list[LexicalWord] = []
    for offset, match in enumerate(matches):
        character_span = match.span()
        words.append(
            LexicalWord(
                index=first_word_index + offset,
                text=match.group(),
                box=_approximate_sub_box(region.box, character_span, len(region.text)),
                source_region_index=region.source_index,
                source_region_text=region.text,
                source_region_box=region.box,
                source_character_span=character_span,
            )
        )
    return tuple(words)


def build_lexical_words(
    texts: Sequence[str],
    boxes: Sequence[Sequence[int]],
) -> tuple[LexicalWord, ...]:
    """Convert raw SROIE OCR regions to reading-ordered lexical words."""

    words: list[LexicalWord] = []
    for region in normalize_ocr_regions(texts, boxes):
        words.extend(split_ocr_region(region, first_word_index=len(words)))
    return tuple(words)


def _approximate_sub_box(
    box: Box,
    character_span: tuple[int, int],
    text_length: int,
) -> Box:
    x0, y0, x1, y1 = box
    start, end = character_span
    width = x1 - x0
    word_x0 = x0 + (width * start) // text_length
    word_x1 = x0 + (width * end) // text_length
    return word_x0, y0, word_x1, y1
