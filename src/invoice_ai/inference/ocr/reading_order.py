"""Deterministic reading order sorting for OCR extraction."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from invoice_ai.inference.errors import InferenceValidationError
from invoice_ai.inference.ocr.base import Box, OcrResult


@dataclass
class _TextLine:
    y_min: int
    y_max: int
    items: list[tuple[Box, str, int]]

    @property
    def height(self) -> int:
        return max(1, self.y_max - self.y_min)

    def overlap_ratio(self, y0: int, y1: int) -> float:
        box_h = max(1, y1 - y0)
        overlap = max(0, min(self.y_max, y1) - max(self.y_min, y0))
        return overlap / min(self.height, box_h)

    def add_item(self, item: tuple[Box, str, int]) -> None:
        box = item[0]
        self.y_min = min(self.y_min, box[1])
        self.y_max = max(self.y_max, box[3])
        self.items.append(item)


def sort_reading_order(
    words: Sequence[str],
    boxes: Sequence[Sequence[int]],
    *,
    line_threshold: float = 0.5,
    use_line_clustering: bool = True,
) -> tuple[tuple[str, ...], tuple[Box, ...]]:
    """Sort words and bounding boxes in natural reading order (top-to-bottom, left-to-right).

    If use_line_clustering is True, words with significant vertical overlap are grouped into
    lines, preventing vertical jitter from placing a right-hand word ahead of a left-hand word.

    Args:
        words: Sequence of extracted OCR word strings.
        boxes: Sequence of 4-coordinate bounding boxes (x0, y0, x1, y1).
        line_threshold: Minimum vertical overlap ratio to group words into the same line.
        use_line_clustering: Whether to use line clustering or pure geometric (y0, x0) sorting.

    Returns:
        Tuple of (sorted_words, sorted_boxes).
    """
    if len(words) != len(boxes):
        raise InferenceValidationError(
            f"Words and boxes must have equal lengths ({len(words)} != {len(boxes)})."
        )

    if not words:
        return (), ()

    validated_items: list[tuple[Box, str, int]] = []
    for index, (word, box) in enumerate(zip(words, boxes, strict=True)):
        if not isinstance(word, str) or not word.strip():
            raise InferenceValidationError(
                f"Word at index {index} must be a non-empty string; got {word!r}."
            )
        if len(box) != 4:
            raise InferenceValidationError(
                f"Box at index {index} must have 4 coordinates; got {box}."
            )
        x0, y0, x1, y1 = (int(c) for c in box)
        if min(x0, y0, x1, y1) < 0:
            raise InferenceValidationError(
                f"Box at index {index} coordinates must be non-negative; got {box}."
            )
        if x0 > x1 or y0 > y1:
            raise InferenceValidationError(
                f"Box at index {index} must have x0 <= x1 and y0 <= y1; got {box}."
            )
        validated_items.append(((x0, y0, x1, y1), word.strip(), index))

    if len(validated_items) == 1:
        single = validated_items[0]
        return (single[1],), (single[0],)

    if not use_line_clustering or line_threshold <= 0:
        # Pure geometric sorting: top-to-bottom, left-to-right, then index tie-breaker
        sorted_items = sorted(
            validated_items,
            key=lambda item: (item[0][1], item[0][0], item[0][3], item[0][2], item[2]),
        )
        return (
            tuple(item[1] for item in sorted_items),
            tuple(item[0] for item in sorted_items),
        )

    # Sort tentatively by top y0, then left x0
    initial_sorted = sorted(
        validated_items,
        key=lambda item: (item[0][1], item[0][0], item[0][3], item[0][2], item[2]),
    )

    lines: list[_TextLine] = []
    for item in initial_sorted:
        box = item[0]
        y0, y1 = box[1], box[3]

        best_line: _TextLine | None = None
        best_overlap = 0.0

        for line in lines:
            overlap = line.overlap_ratio(y0, y1)
            if overlap >= line_threshold and overlap > best_overlap:
                best_overlap = overlap
                best_line = line

        if best_line is not None:
            best_line.add_item(item)
        else:
            lines.append(_TextLine(y_min=y0, y_max=y1, items=[item]))

    # Sort lines by top y_min, then left-most x
    lines.sort(key=lambda line: (line.y_min, min(it[0][0] for it in line.items)))

    sorted_words: list[str] = []
    sorted_boxes: list[Box] = []

    for line in lines:
        # Within each line, sort words left-to-right (x0, then y0, then x1, then y1)
        line.items.sort(
            key=lambda item: (item[0][0], item[0][1], item[0][2], item[0][3], item[2])
        )
        for box, word, _ in line.items:
            sorted_words.append(word)
            sorted_boxes.append(box)

    return tuple(sorted_words), tuple(sorted_boxes)


def sort_ocr_result(
    result: OcrResult,
    *,
    line_threshold: float = 0.5,
    use_line_clustering: bool = True,
) -> OcrResult:
    """Sort an OcrResult in natural reading order."""
    if not isinstance(result, OcrResult):
        raise InferenceValidationError("result must be an instance of OcrResult.")
    sorted_words, sorted_boxes = sort_reading_order(
        result.words,
        result.boxes,
        line_threshold=line_threshold,
        use_line_clustering=use_line_clustering,
    )
    return OcrResult(words=sorted_words, boxes=sorted_boxes)

