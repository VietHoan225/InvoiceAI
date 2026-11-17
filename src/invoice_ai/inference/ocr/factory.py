"""Factory for creating OCR engines by name."""

from __future__ import annotations

from typing import Any

from invoice_ai.inference.errors import OcrEngineError
from invoice_ai.inference.ocr.base import OcrEngine
from invoice_ai.inference.ocr.mock import MockOcrEngine
from invoice_ai.inference.ocr.paddle import PaddleOcrEngine
from invoice_ai.inference.ocr.tesseract import TesseractOcrEngine

SUPPORTED_OCR_ENGINES: frozenset[str] = frozenset({"mock", "paddle", "paddleocr", "tesseract"})


def get_ocr_engine(
    name: str = "mock",
    **kwargs: Any,
) -> OcrEngine:
    """Create and return an OCR engine instance by name.

    Args:
        name: Name of the OCR engine ('mock', 'tesseract', or 'paddle'/'paddleocr').
        **kwargs: Additional parameters forwarded to the engine constructor.

    Returns:
        An instance conforming to the OcrEngine protocol.

    Raises:
        OcrEngineError: If the specified engine name is unsupported.
    """
    normalized_name = name.strip().lower()
    if normalized_name == "mock":
        return MockOcrEngine(**kwargs)
    if normalized_name == "tesseract":
        return TesseractOcrEngine(**kwargs)
    if normalized_name in ("paddle", "paddleocr"):
        return PaddleOcrEngine(**kwargs)

    supported = ", ".join(sorted(f"'{engine}'" for engine in sorted(SUPPORTED_OCR_ENGINES)))
    raise OcrEngineError(
        f"Unsupported OCR engine: {name!r}. Supported engines are: {supported}."
    )
