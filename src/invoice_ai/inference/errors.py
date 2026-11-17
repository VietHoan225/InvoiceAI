"""Exceptions raised during inference and OCR extraction."""

from __future__ import annotations


class InferenceError(Exception):
    """Base exception for all inference and OCR failures."""


class OcrEngineError(InferenceError):
    """Raised when an OCR engine fails to initialize or process an image."""


class InferenceValidationError(InferenceError):
    """Raised when input images, predictions, or parameters are invalid."""

