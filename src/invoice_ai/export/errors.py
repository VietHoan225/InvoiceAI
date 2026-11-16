"""Exceptions raised during checkpoint export and model artifact loading."""

from __future__ import annotations

from invoice_ai.config import ConfigError


class ExportError(ConfigError):
    """Base exception for checkpoint export and artifact loading failures."""


class ExportValidationError(ExportError):
    """Raised when checkpoint, configuration, or destination violates the export contract."""

