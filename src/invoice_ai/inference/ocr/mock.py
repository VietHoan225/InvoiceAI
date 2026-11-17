"""Mock OCR engine for offline, CPU-only testing and validation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from PIL import Image

from invoice_ai.inference.errors import InferenceValidationError, OcrEngineError
from invoice_ai.inference.ocr.base import Box, OcrResult
from invoice_ai.inference.ocr.reading_order import sort_ocr_result

DEFAULT_MOCK_WORDS: tuple[str, ...] = (
    "AEON",
    "CO.",
    "3RD",
    "FLR",
    "14/03/2018",
    "TOTAL",
    "21.50",
)

DEFAULT_MOCK_BOXES: tuple[Box, ...] = (
    (10, 20, 100, 40),
    (110, 20, 180, 40),
    (10, 50, 70, 70),
    (80, 50, 140, 70),
    (10, 80, 120, 100),
    (10, 110, 80, 130),
    (100, 110, 170, 130),
)


class MockOcrEngine:
    """Mock OCR engine returning predetermined words and boxes."""

    def __init__(
        self,
        words: Sequence[str] | None = None,
        boxes: Sequence[Sequence[int]] | None = None,
        *,
        results_by_image_size: Mapping[tuple[int, int], OcrResult] | None = None,
        sort_reading_order_enabled: bool = True,
        line_threshold: float = 0.5,
    ) -> None:
        if words is None and boxes is None:
            self._default_result = OcrResult(
                words=DEFAULT_MOCK_WORDS,
                boxes=DEFAULT_MOCK_BOXES,
            )
        elif words is not None and boxes is not None:
            self._default_result = OcrResult(
                words=tuple(words),
                boxes=tuple(tuple(int(c) for c in b) for b in boxes),  # type: ignore[misc]
            )
        else:
            raise InferenceValidationError("Both words and boxes must be provided together.")

        self._results_by_image_size = dict(results_by_image_size) if results_by_image_size else {}
        self._sort_reading_order_enabled = sort_reading_order_enabled
        self._line_threshold = line_threshold

    def extract(self, image: Image.Image) -> OcrResult:
        """Extract mock OCR words and boxes for the provided image."""
        if not isinstance(image, Image.Image):
            raise OcrEngineError(f"image must be a PIL.Image.Image; got {type(image)}.")

        result = self._results_by_image_size.get(image.size, self._default_result)
        if self._sort_reading_order_enabled:
            return sort_ocr_result(result, line_threshold=self._line_threshold)
        return result
