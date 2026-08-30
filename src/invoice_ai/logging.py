"""Logging setup shared by future commands and pipelines."""

from __future__ import annotations

import logging

DEFAULT_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"


def configure_logging(level: str = "INFO", *, force: bool = False) -> logging.Logger:
    """Configure application logging and return the package logger."""

    normalized_level = level.upper()
    numeric_level = logging.getLevelNamesMapping().get(normalized_level)
    if numeric_level is None:
        raise ValueError(f"Unknown logging level: {level}")

    logging.basicConfig(level=numeric_level, format=DEFAULT_FORMAT, force=force)
    logging.captureWarnings(True)
    package_logger = logging.getLogger("invoice_ai")
    package_logger.setLevel(numeric_level)
    return package_logger
