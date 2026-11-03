from datetime import datetime, timezone
from pathlib import Path

import pytest

from invoice_ai.config import ConfigError
from invoice_ai.data.dataset import (
    PreparationSettings,
    prepare_dataset,
)
from invoice_ai.data.download import DatasetSource, acquire_dataset
from invoice_ai.data.exclusions import (
    RecordExclusion,
    RecordExclusionError,
    apply_exclusions,
    parse_record_exclusions,
)
from invoice_ai.data.schema import SchemaValidationError, inventory_dataset

REVISION = "bffe40c26759f3376ec2b3ae9031dbba54cd587c"


class FakeSplit(list[dict[str, object]]):
    features = {"source": "synthetic-sroie"}


class ColumnarSplit(FakeSplit):
    """Mimics the Hugging Face column access used to look up keys cheaply."""

    column_names = ["key"]

    def __getitem__(self, item):  # type: ignore[no-untyped-def]
        if item == "key":
            return [record["key"] for record in self]
        return super().__getitem__(item)


def make_record(key: str, *, total: object = "12.34", address: object = "1 Main Street"):
    return {
        "image": object(),
        "key": key,
        "image_size": {"width": 600, "height": 900},
        "entities": {
            "company": "Example Store",
            "address": address,
            "date": "2026-09-03",
            "total": total,
        },
        "words": ["TOTAL: 12.34", "2026/09/03", "1 Main Street", "Example Store"],
        "bboxes": [
            [0, 700, 120, 720],
            [0, 500, 100, 520],
            [0, 300, 180, 320],
            [0, 100, 160, 120],
        ],
    }


def make_dataset(split_type: type[FakeSplit] = FakeSplit) -> dict[str, FakeSplit]:
    train = [make_record(f"train-{index:02d}") for index in range(10)]
    train[3] = make_record("train-03", total="")
    train[7] = make_record("train-07", address=None)
    return {
        "train": split_type(train),
        "test": split_type([make_record("test-01"), make_record("test-02")]),
    }


EXCLUSIONS = (
    RecordExclusion("train", "train-03", "empty total"),
    RecordExclusion("train", "train-07", "null address"),
)


def make_settings(tmp_path: Path, **changes: object) -> PreparationSettings:
    values: dict[str, object] = {
        "dataset_repository": "jsdnrs/ICDAR2019-SROIE",
        "source_revision": REVISION,
        "processed_root": tmp_path / "processed",
        "preparation_version": "sroie-preparation-v1",
        "schema_version": 1,
        "preprocessing_version": "lexical-bio-v2",
        "preprocessing_config": {
            "alignment_method": "strict_normalized",
            "ambiguous_policy": "label_all_occurrences",
            "ocr_source": "sroie_provided",
            "coordinate_space": "source_image",
            "lexical_split": "whitespace",
            "reading_order": "top_left_bottom_right_source_index",
        },
        "split_seed": 42,
        "validation_ratio": 0.2,
    }
    values.update(changes)
    return PreparationSettings(**values)  # type: ignore[arg-type]


def config_with(entries: object) -> dict[str, object]:
    return {"data": {"excluded_records": entries}}


def test_missing_exclusion_list_means_no_exclusions() -> None:
    assert parse_record_exclusions({"data": {}}) == ()


def test_parse_returns_sorted_exclusions() -> None:
    parsed = parse_record_exclusions(
        config_with(
            [
                {"split": "train", "key": "b", "reason": "r2"},
                {"split": "train", "key": "a", "reason": "r1"},
            ]
        )
    )
    assert [item.key for item in parsed] == ["a", "b"]


@pytest.mark.parametrize(
    "entries, message",
    [
        ([{"split": "test", "key": "a", "reason": "r"}], "held-out test split"),
        ([{"split": "train", "key": "a", "reason": " "}], "reason must be a non-empty"),
        ([{"split": "train", "key": "", "reason": "r"}], "key must be a non-empty"),
        ([{"split": "train", "key": "a", "reason": "r", "extra": 1}], "Unknown"),
        (
            [
                {"split": "train", "key": "a", "reason": "r"},
                {"split": "train", "key": "a", "reason": "again"},
            ],
            "duplicate",
        ),
        ("train-03", "must be a list"),
    ],
)
def test_parse_rejects_unsafe_entries(entries: object, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        parse_record_exclusions(config_with(entries))


@pytest.mark.parametrize("split_type", [FakeSplit, ColumnarSplit])
def test_apply_removes_only_the_invalid_records(split_type: type[FakeSplit]) -> None:
    filtered = apply_exclusions(make_dataset(split_type), EXCLUSIONS)

    keys = [record["key"] for record in filtered["train"]]
    assert len(filtered["train"]) == 8
    assert "train-03" not in keys and "train-07" not in keys
    assert keys == sorted(keys)
    assert len(filtered["test"]) == 2
    assert inventory_dataset(filtered).splits["train"].example_count == 8


def test_without_exclusions_invalid_records_still_fail() -> None:
    with pytest.raises(SchemaValidationError, match="'total' must be a non-empty"):
        inventory_dataset(make_dataset())


def test_stale_exclusion_for_missing_record_fails() -> None:
    stale = (RecordExclusion("train", "train-99", "gone"),)
    with pytest.raises(RecordExclusionError, match="not found"):
        apply_exclusions(make_dataset(), stale)


def test_exclusion_of_valid_record_fails() -> None:
    valid = (RecordExclusion("train", "train-01", "looks fine"),)
    with pytest.raises(RecordExclusionError, match="is valid"):
        apply_exclusions(make_dataset(), valid)


def test_acquisition_records_exclusions_in_manifest(tmp_path: Path) -> None:
    source = DatasetSource(
        repository="jsdnrs/ICDAR2019-SROIE",
        revision=REVISION,
        raw_root=tmp_path / "raw",
    )
    result = acquire_dataset(
        source,
        loader=lambda repository, revision, cache_dir: make_dataset(),
        acquired_at=datetime(2026, 8, 30, 12, 0, tzinfo=timezone.utc),
        exclusions=EXCLUSIONS,
    )

    assert result.manifest["inventory"]["splits"]["train"]["example_count"] == 8
    assert result.manifest["validation"]["excluded_records"] == [
        {"key": "train-03", "reason": "empty total", "split": "train"},
        {"key": "train-07", "reason": "null address", "split": "train"},
    ]


def test_preparation_drops_excluded_records_and_changes_fingerprint(
    tmp_path: Path,
) -> None:
    prepared = prepare_dataset(
        make_dataset(), make_settings(tmp_path, excluded_records=EXCLUSIONS)
    )

    document_ids = {record.document_id for record in prepared.records}
    assert len(prepared.records) == 10
    assert "train-03" not in document_ids and "train-07" not in document_ids
    assert prepared.manifest["fingerprint_inputs"]["dataset"]["excluded_records"] == [
        {"key": "train-03", "reason": "empty total", "split": "train"},
        {"key": "train-07", "reason": "null address", "split": "train"},
    ]

    clean = {
        "train": FakeSplit(
            [
                record
                for record in make_dataset()["train"]
                if record["key"] not in {"train-03", "train-07"}
            ]
        ),
        "test": make_dataset()["test"],
    }
    unexcluded = prepare_dataset(clean, make_settings(tmp_path))
    assert unexcluded.fingerprint != prepared.fingerprint
