"""Conservative English/SROIE entity post-processing for raw-image OCR inference."""

from __future__ import annotations

import re
from collections.abc import Callable

_MULTI_SPACE_RE = re.compile(r"\s+")
_COMMA_LETTER_RE = re.compile(r",(?=[A-Za-z])")
_DATE_WITH_TIME_RE = re.compile(
    r"^(\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}[/-]\d{1,2}[/-]\d{1,2})"
    r"(?:\s*\d{1,2}:\d{2}(?::\d{2})?\s*(?:[AP]M)?)?$",
    re.IGNORECASE,
)
_TOTAL_CURRENCY_RE = re.compile(r"^(?:RM|MYR|USD|SGD|S\$|\$)\s*", re.IGNORECASE)
_TOTAL_SPACE_DECIMAL_RE = re.compile(r"(\d)\s*\.\s*(\d)")


def _clean_whitespace(text: str) -> str:
    return _MULTI_SPACE_RE.sub(" ", text).strip()


def clean_company(text: str) -> str:
    """Normalize spacing in an extracted company name."""
    return _clean_whitespace(text)


def clean_address(text: str) -> str:
    """Normalize spacing and comma-letter boundaries in an extracted address."""
    cleaned = _COMMA_LETTER_RE.sub(", ", text)
    return _clean_whitespace(cleaned)


def clean_date(text: str) -> str:
    """Strip glued timestamps from numeric receipt dates (e.g. ``15/01/201911:05:16AM``)."""
    cleaned = _clean_whitespace(text)
    match = _DATE_WITH_TIME_RE.match(cleaned)
    if match:
        return match.group(1)
    return cleaned


def clean_total(text: str) -> str:
    """Strip common currency prefixes and accidental spaces around decimal points."""
    cleaned = _clean_whitespace(text)
    cleaned = _TOTAL_CURRENCY_RE.sub("", cleaned)
    cleaned = _TOTAL_SPACE_DECIMAL_RE.sub(r"\1.\2", cleaned)
    return cleaned.strip()


_FIELD_CLEANERS: dict[str, Callable[[str], str]] = {
    "company": clean_company,
    "address": clean_address,
    "date": clean_date,
    "total": clean_total,
}


def postprocess_entities(entities: dict[str, str | None]) -> dict[str, str | None]:
    """Apply conservative field-level formatting cleanup to extracted entities."""
    cleaned: dict[str, str | None] = {}
    for field, value in entities.items():
        if value is None:
            cleaned[field] = None
            continue
        cleaner = _FIELD_CLEANERS.get(field, _clean_whitespace)
        normalized = cleaner(value)
        cleaned[field] = normalized if normalized else None
    return cleaned

