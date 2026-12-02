"""End-to-end inference and raw-image OCR pipeline for invoice key information extraction."""

from __future__ import annotations

from invoice_ai.inference.encoding import (
    InferenceEncodingSettings,
    encode_unannotated_image,
)
from invoice_ai.inference.errors import (
    InferenceError,
    InferenceValidationError,
    OcrEngineError,
)
from invoice_ai.inference.ocr import (
    Box,
    MockOcrEngine,
    OcrEngine,
    OcrResult,
    PaddleOcrEngine,
    TesseractOcrEngine,
    get_ocr_engine,
    sort_ocr_result,
    sort_reading_order,
)
from invoice_ai.inference.pipeline import (
    InferenceResult,
    InvoicePredictor,
    load_predictor,
)
from invoice_ai.inference.postprocess import postprocess_entities
from invoice_ai.inference.server import (
    create_server,
    serialize_inference_result,
    serve,
)
from invoice_ai.inference.visualization import FIELD_COLORS, visualize_prediction

__all__ = [
    "Box",
    "FIELD_COLORS",
    "InferenceEncodingSettings",
    "InferenceError",
    "InferenceResult",
    "InferenceValidationError",
    "InvoicePredictor",
    "MockOcrEngine",
    "OcrEngine",
    "OcrResult",
    "OcrEngineError",
    "PaddleOcrEngine",
    "TesseractOcrEngine",
    "create_server",
    "encode_unannotated_image",
    "get_ocr_engine",
    "load_predictor",
    "postprocess_entities",
    "serialize_inference_result",
    "serve",
    "sort_ocr_result",
    "sort_reading_order",
    "visualize_prediction",
]
