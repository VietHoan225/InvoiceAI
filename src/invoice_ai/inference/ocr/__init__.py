"""OCR adapter layer for extracting words and coordinates from raw images."""

from __future__ import annotations

from invoice_ai.inference.ocr.base import Box, OcrEngine, OcrResult
from invoice_ai.inference.ocr.factory import get_ocr_engine
from invoice_ai.inference.ocr.mock import MockOcrEngine
from invoice_ai.inference.ocr.paddle import PaddleOcrEngine
from invoice_ai.inference.ocr.reading_order import sort_ocr_result, sort_reading_order
from invoice_ai.inference.ocr.tesseract import TesseractOcrEngine

__all__ = [
    "Box",
    "MockOcrEngine",
    "OcrEngine",
    "OcrResult",
    "PaddleOcrEngine",
    "TesseractOcrEngine",
    "get_ocr_engine",
    "sort_ocr_result",
    "sort_reading_order",
]
