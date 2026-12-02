"""Unit tests for English/SROIE entity post-processing."""

from __future__ import annotations

from invoice_ai.inference.postprocess import (
    clean_address,
    clean_company,
    clean_date,
    clean_total,
    postprocess_entities,
)


def test_clean_company_normalizes_whitespace() -> None:
    assert clean_company("  AEON   CO.  (M) BHD  ") == "AEON CO. (M) BHD"


def test_clean_address_separates_glued_comma_letters() -> None:
    assert (
        clean_address("NO2&4 JALAN BAYU4, 81750MASAI,JOHOR")
        == "NO2&4 JALAN BAYU4, 81750MASAI, JOHOR"
    )


def test_clean_date_strips_glued_timestamp() -> None:
    assert clean_date("15/01/201911:05:16AM") == "15/01/2019"
    assert clean_date("15/06/2018 12:41") == "15/06/2018"
    assert clean_date("14/03/2018") == "14/03/2018"
    assert clean_date("2020-05-01") == "2020-05-01"


def test_clean_total_strips_currency_and_decimal_spaces() -> None:
    assert clean_total("RM 193.00") == "193.00"
    assert clean_total("$ 42 . 50") == "42.50"
    assert clean_total("1,234.56") == "1,234.56"


def test_postprocess_entities_preserves_none_and_cleans_fields() -> None:
    raw = {
        "company": "  OJC   MARKETING ",
        "address": "81750MASAI,JOHOR",
        "date": "15/01/201911:05:16AM",
        "total": "RM 193.00",
        "extra": None,
    }
    assert postprocess_entities(raw) == {
        "company": "OJC MARKETING",
        "address": "81750MASAI, JOHOR",
        "date": "15/01/2019",
        "total": "193.00",
        "extra": None,
    }

