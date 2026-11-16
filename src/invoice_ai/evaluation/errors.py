"""Errors raised by the evaluation package."""

from __future__ import annotations


class EvaluationError(ValueError):
    """Raised when predictions, metrics inputs, or a checkpoint are invalid."""
