import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from invoice_ai.data.download import (
    DatasetSource,
    ImmutableRevisionError,
    acquire_dataset,
    build_manifest,
    validate_immutable_revision,
)
from invoice_ai.data.schema import inventory_dataset

REVISION = "bffe40c26759f3376ec2b3ae9031dbba54cd587c"


class FakeSplit(list[dict[str, object]]):
    features = {"source": "synthetic-sroie"}


def make_record(key: str) -> dict[str, object]:
    return {
        "image": object(),
        "key": key,
        "image_size": {"width": 100, "height": 200},
        "entities": {
            "company": "Store",
            "address": "Road",
            "date": "2026-08-30",
            "total": "1.00",
        },
        "words": ["Store", "1.00"],
        "bboxes": [[1, 1, 20, 10], [40, 150, 60, 160]],
    }


def make_dataset() -> dict[str, FakeSplit]:
    return {
        "train": FakeSplit([make_record("train-1")]),
        "test": FakeSplit([make_record("test-1")]),
    }


@pytest.mark.parametrize("revision", ["", "main", "master", "latest", "bffe40c"])
def test_immutable_revision_is_required(revision: str) -> None:
    with pytest.raises(ImmutableRevisionError, match="40-character hexadecimal commit SHA"):
        validate_immutable_revision(revision)


def test_full_commit_revision_is_accepted() -> None:
    assert validate_immutable_revision(REVISION) == REVISION


def test_mocked_acquisition_writes_valid_provenance_without_network(tmp_path: Path) -> None:
    calls: list[tuple[str, str, Path]] = []

    def loader(repository: str, revision: str, cache_dir: Path) -> dict[str, FakeSplit]:
        calls.append((repository, revision, cache_dir))
        return make_dataset()

    source = DatasetSource(
        repository="jsdnrs/ICDAR2019-SROIE",
        revision=REVISION,
        raw_root=tmp_path / "raw",
    )
    acquired_at = datetime(2026, 8, 30, 12, 0, tzinfo=timezone.utc)

    result = acquire_dataset(source, loader=loader, acquired_at=acquired_at)

    assert calls == [(source.repository, REVISION, source.cache_dir)]
    assert result.manifest_path.is_file()
    persisted = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert persisted == result.manifest
    assert persisted["dataset"] == {"repository": source.repository, "revision": REVISION}
    assert persisted["acquisition"]["timestamp_utc"] == "2026-08-30T12:00:00Z"
    assert persisted["inventory"]["total_examples"] == 2
    assert persisted["inventory"]["splits"]["train"]["example_count"] == 1
    assert persisted["tool"]["name"] == "invoice-ai"
    assert len(persisted["integrity"]["inventory_sha256"]) == 64


def test_manifest_is_deterministic_except_for_timestamp(tmp_path: Path) -> None:
    source = DatasetSource(
        repository="jsdnrs/ICDAR2019-SROIE",
        revision=REVISION,
        raw_root=tmp_path,
    )
    inventory = inventory_dataset(make_dataset())
    first = build_manifest(
        source,
        inventory,
        acquired_at=datetime(2026, 8, 30, 12, 0, tzinfo=timezone.utc),
    )
    second = build_manifest(
        source,
        inventory,
        acquired_at=datetime(2026, 8, 31, 12, 0, tzinfo=timezone.utc),
    )

    first_without_time = {key: value for key, value in first.items() if key != "acquisition"}
    second_without_time = {key: value for key, value in second.items() if key != "acquisition"}
    assert first_without_time == second_without_time
    assert first["acquisition"] != second["acquisition"]


def test_config_without_revision_is_rejected(tmp_path: Path) -> None:
    source_config = {
        "data": {
            "dataset_id": "jsdnrs/ICDAR2019-SROIE",
            "raw_root": str(tmp_path),
        }
    }

    with pytest.raises(ImmutableRevisionError, match="immutable 40-character commit SHA"):
        DatasetSource.from_config(source_config)
