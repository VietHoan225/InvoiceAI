import logging

import pytest

from invoice_ai.logging import configure_logging


def test_configure_logging_returns_package_logger() -> None:
    logger = configure_logging("INFO")

    assert logger.name == "invoice_ai"
    assert logger.getEffectiveLevel() == logging.INFO


def test_configure_logging_rejects_unknown_level() -> None:
    with pytest.raises(ValueError, match="Unknown logging level"):
        configure_logging("not-a-level")
