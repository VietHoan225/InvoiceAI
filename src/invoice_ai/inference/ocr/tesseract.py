"""Tesseract OCR adapter for raw image text extraction."""

from __future__ import annotations

import logging
from typing import Any

from PIL import Image

from invoice_ai.inference.errors import OcrEngineError
from invoice_ai.inference.ocr.base import Box, OcrResult
from invoice_ai.inference.ocr.reading_order import sort_ocr_result

LOGGER = logging.getLogger(__name__)


class TesseractOcrEngine:
    """OCR engine adapter wrapping Tesseract (via pytesseract)."""

    def __init__(
        self,
        *,
        lang: str = "eng",
        tesseract_cmd: str | None = None,
        pytesseract_module: Any | None = None,
        min_confidence: float = 0.0,
        sort_reading_order_enabled: bool = True,
        line_threshold: float = 0.5,
    ) -> None:
        self.lang = lang
        self.min_confidence = min_confidence
        self.sort_reading_order_enabled = sort_reading_order_enabled
        self.line_threshold = line_threshold

        if pytesseract_module is not None:
            self._pytesseract = pytesseract_module
        else:
            try:
                import pytesseract

                self._pytesseract = pytesseract
            except ImportError as error:
                raise OcrEngineError(
                    "pytesseract is required to use TesseractOcrEngine. "
                    "Install it with 'pip install pytesseract' and ensure the "
                    "tesseract-ocr system binary is installed."
                ) from error

        if tesseract_cmd is not None:
            if hasattr(self._pytesseract, "pytesseract"):
                self._pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
            elif hasattr(self._pytesseract, "tesseract_cmd"):
                self._pytesseract.tesseract_cmd = tesseract_cmd

    def extract(self, image: Image.Image) -> OcrResult:
        """Extract words and bounding boxes from a raw image using Tesseract."""
        if not isinstance(image, Image.Image):
            raise OcrEngineError(f"image must be a PIL.Image.Image; got {type(image)}.")

        # Ensure image is in RGB format for consistent OCR processing
        if image.mode not in ("RGB", "L"):
            processed_image = image.convert("RGB")
        else:
            processed_image = image

        try:
            output_type = getattr(
                getattr(self._pytesseract, "Output", None),
                "DICT",
                "dict",
            )
            data = self._pytesseract.image_to_data(
                processed_image,
                lang=self.lang,
                output_type=output_type,
            )
        except Exception as error:
            raise OcrEngineError(f"Tesseract OCR extraction failed: {error}.") from error

        words, boxes = self._parse_tesseract_data(data, image_size=image.size)
        result = OcrResult(words=words, boxes=boxes)

        if self.sort_reading_order_enabled:
            return sort_ocr_result(result, line_threshold=self.line_threshold)
        return result

    def _parse_tesseract_data(
        self,
        data: dict[str, list[Any]],
        image_size: tuple[int, int],
    ) -> tuple[tuple[str, ...], tuple[Box, ...]]:
        img_w, img_h = image_size
        raw_texts = data.get("text", [])
        raw_lefts = data.get("left", [])
        raw_tops = data.get("top", [])
        raw_widths = data.get("width", [])
        raw_heights = data.get("height", [])
        raw_confs = data.get("conf", [])

        num_items = len(raw_texts)
        words: list[str] = []
        boxes: list[Box] = []

        for i in range(num_items):
            raw_text = raw_texts[i]
            if raw_text is None:
                continue
            text = str(raw_text).strip()
            if not text:
                continue

            conf = 0.0
            if i < len(raw_confs):
                try:
                    conf = float(raw_confs[i])
                except (ValueError, TypeError):
                    conf = 0.0

            if conf >= 0 and conf < self.min_confidence:
                continue

            try:
                left = int(raw_lefts[i])
                top = int(raw_tops[i])
                width = int(raw_widths[i])
                height = int(raw_heights[i])
            except (IndexError, ValueError, TypeError):
                continue

            x0 = max(0, min(img_w, left))
            y0 = max(0, min(img_h, top))
            x1 = max(0, min(img_w, left + max(1, width)))
            y1 = max(0, min(img_h, top + max(1, height)))

            if x1 <= x0:
                x1 = min(img_w, x0 + 1)
            if y1 <= y0:
                y1 = min(img_h, y0 + 1)

            words.append(text)
            boxes.append((x0, y0, x1, y1))

        return tuple(words), tuple(boxes)

