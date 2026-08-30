from collections.abc import Callable
from copy import deepcopy

import pytest

from invoice_ai.data.schema import SchemaValidationError, inventory_dataset


class FakeSplit(list[dict[str, object]]):
    features = {
        "bboxes": "list[list[int64]]",
        "entities": "mapping[string]",
        "image": "image",
        "image_size": "mapping[int64]",
        "key": "string",
        "words": "list[string]",
    }


def make_record(key: str = "receipt-1") -> dict[str, object]:
    return {
        "image": object(),
        "key": key,
        "image_size": {"width": 600, "height": 900},
        "entities": {
            "company": "Example Store",
            "address": "1 Example Road",
            "date": "2026-08-30",
            "total": "12.34",
        },
        "words": ["Example Store", "TOTAL", "12.34"],
        "bboxes": [[10, 10, 120, 30], [10, 700, 80, 720], [90, 700, 140, 720]],
    }


def make_dataset() -> dict[str, FakeSplit]:
    return {
        "train": FakeSplit([make_record("train-1"), make_record("train-2")]),
        "test": FakeSplit([make_record("test-1")]),
    }


def test_expected_sroie_schema_passes_and_counts_actual_records() -> None:
    inventory = inventory_dataset(make_dataset())

    assert inventory.total_examples == 3
    assert inventory.splits["train"].example_count == 2
    assert inventory.splits["test"].observed_schema["words"] == "list[string]"


def test_missing_required_field_fails_loudly() -> None:
    dataset = make_dataset()
    del dataset["train"][0]["bboxes"]

    with pytest.raises(SchemaValidationError, match="missing required fields: bboxes"):
        inventory_dataset(dataset)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda record: record.update(words=[]), "words.*non-empty sequence"),
        (lambda record: record.update(bboxes=[[20, 10, 5, 30]]), "invalid coordinate"),
        (
            lambda record: record.update(entities={"company": "Example Store"}),
            "missing entity fields",
        ),
        (lambda record: record.update(image_size={"width": 600}), "image_size.height"),
    ],
)
def test_malformed_records_fail_loudly(
    mutation: Callable[[dict[str, object]], None],
    message: str,
) -> None:
    dataset = make_dataset()
    record = deepcopy(dataset["train"][0])
    mutation(record)
    dataset["train"][0] = record

    with pytest.raises(SchemaValidationError, match=message):
        inventory_dataset(dataset)


def test_missing_required_split_fails_loudly() -> None:
    dataset = make_dataset()
    del dataset["test"]

    with pytest.raises(SchemaValidationError, match="missing required splits: test"):
        inventory_dataset(dataset)
