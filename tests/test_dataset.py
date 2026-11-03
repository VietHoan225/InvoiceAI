import gc
import json
import weakref
from dataclasses import replace
from pathlib import Path

import pytest

from invoice_ai.data.dataset import (
    DatasetPreparationError,
    PreparationSettings,
    compute_deterministic_fingerprint,
    prepare_dataset,
    write_prepared_dataset,
)

REVISION = "bffe40c26759f3376ec2b3ae9031dbba54cd587c"


class FakeSplit(list[dict[str, object]]):
    features = {"source": "synthetic-sroie"}


def make_record(key: str, *, total: str = "12.34") -> dict[str, object]:
    return {
        "image": object(),
        "key": key,
        "image_size": {"width": 600, "height": 900},
        "entities": {
            "company": "Example Store",
            "address": "1 Main Street",
            "date": "2026-09-03",
            "total": total,
        },
        "words": [
            "TOTAL: 12.34",
            "2026/09/03",
            "1 Main Street",
            "Example Store",
        ],
        "bboxes": [
            [0, 700, 120, 720],
            [0, 500, 100, 520],
            [0, 300, 180, 320],
            [0, 100, 160, 120],
        ],
    }


def make_dataset(train_count: int = 10) -> dict[str, FakeSplit]:
    return {
        "train": FakeSplit(
            [make_record(f"train-{index:02d}") for index in range(train_count)]
        ),
        "test": FakeSplit([make_record("test-02"), make_record("test-01")]),
    }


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
        "split_strategy": "seeded_document",
    }
    values.update(changes)
    return PreparationSettings(**values)


def test_fingerprint_is_deterministic_and_ignores_volatile_timestamps() -> None:
    first = {
        "dataset": {"repository": "example/data", "revision": REVISION},
        "config": {"seed": 42, "generated_at": "2026-09-03T00:00:00Z"},
        "timestamp_utc": "2026-09-03T00:00:00Z",
    }
    second = {
        "timestamp_utc": "2099-01-01T00:00:00Z",
        "config": {"generated_at": "2099-01-01T00:00:00Z", "seed": 42},
        "dataset": {"revision": REVISION, "repository": "example/data"},
    }

    assert compute_deterministic_fingerprint(first) == compute_deterministic_fingerprint(
        second
    )


def test_fingerprint_changes_when_relevant_config_changes() -> None:
    baseline = {"dataset": {"revision": REVISION}, "split": {"seed": 42}}
    changed = {"dataset": {"revision": REVISION}, "split": {"seed": 43}}

    assert compute_deterministic_fingerprint(
        baseline
    ) != compute_deterministic_fingerprint(changed)


def test_preparation_is_deterministic_and_preserves_source_test(tmp_path: Path) -> None:
    dataset = make_dataset()
    first = prepare_dataset(dataset, make_settings(tmp_path))
    reordered = {
        "train": FakeSplit(reversed(dataset["train"])),
        "test": FakeSplit(reversed(dataset["test"])),
    }
    second = prepare_dataset(reordered, make_settings(tmp_path))

    assert first.fingerprint == second.fingerprint
    assert first.splits == second.splits
    assert first.manifest == second.manifest
    assert [record.to_dict() for record in first.records] == [
        record.to_dict() for record in second.records
    ]
    assert first.splits.test_ids == ("test-01", "test-02")


def test_processed_schema_preserves_required_source_and_audit_data(tmp_path: Path) -> None:
    dataset = make_dataset()
    dataset["train"][0] = make_record("train-00", total="99.99")

    prepared = prepare_dataset(dataset, make_settings(tmp_path))
    record = next(item for item in prepared.records if item.document_id == "train-00")
    serialized = record.to_dict()

    assert serialized["source_split"] == "train"
    assert serialized["source_revision"] == REVISION
    assert serialized["image_dimensions"] == {"height": 900, "width": 600}
    assert serialized["image"]["uri"].endswith("/train/train-00/image")
    assert serialized["original_entities"]["total"] == "99.99"
    assert serialized["words"][0]["box"] == [0, 100, 86, 120]
    assert serialized["words"][0]["source_region_box"] == [0, 100, 160, 120]
    assert len(serialized["words"]) == len(serialized["bio_labels"])
    assert serialized["alignment_audit"][3]["status"] == "unmatched"
    assert serialized["provenance"]["primary_ocr"] == "sroie_provided"
    assert serialized["preprocessing"]["fingerprint"] == prepared.fingerprint


def test_processed_record_schema_rejects_label_length_mismatch(tmp_path: Path) -> None:
    record = prepare_dataset(make_dataset(), make_settings(tmp_path)).records[0]

    with pytest.raises(DatasetPreparationError, match="equal lengths"):
        replace(record, bio_labels=record.bio_labels[:-1])


def test_manifest_has_counts_membership_statistics_and_reproducibility(
    tmp_path: Path,
) -> None:
    prepared = prepare_dataset(make_dataset(), make_settings(tmp_path))
    manifest = prepared.manifest

    assert manifest["dataset"] == {
        "repository": "jsdnrs/ICDAR2019-SROIE",
        "revision": REVISION,
    }
    assert manifest["split"] == {
        "seed": 42,
        "strategy": "seeded_document",
        "validation_ratio": 0.2,
    }
    assert manifest["splits"]["train"]["count"] == 8
    assert manifest["splits"]["validation"]["count"] == 2
    assert manifest["splits"]["test"]["count"] == 2
    assert manifest["statistics"]["record_count"] == 12
    assert manifest["statistics"]["alignment_status_counts"]["matched"] == 48
    assert manifest["statistics"]["matched_field_ratio"] == 1.0
    assert manifest["reproducibility"]["held_out_test_policy"] == "preserve_source_test"


def test_persisted_output_is_stable_ordered_and_reviewable(tmp_path: Path) -> None:
    prepared = prepare_dataset(make_dataset(), make_settings(tmp_path))

    manifest_path = write_prepared_dataset(prepared)
    first_contents = {
        path.relative_to(prepared.output_root): path.read_text(encoding="utf-8")
        for path in sorted(prepared.output_root.rglob("*"))
        if path.is_file()
    }
    write_prepared_dataset(prepared)
    second_contents = {
        path.relative_to(prepared.output_root): path.read_text(encoding="utf-8")
        for path in sorted(prepared.output_root.rglob("*"))
        if path.is_file()
    }

    assert first_contents == second_contents
    assert manifest_path == prepared.output_root / "manifest.json"
    persisted_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert persisted_manifest == prepared.manifest
    for split in ("train", "validation", "test"):
        lines = (
            prepared.output_root / "records" / f"{split}.jsonl"
        ).read_text(encoding="utf-8").splitlines()
        ids = [json.loads(line)["document_id"] for line in lines]
        assert ids == list(prepared.splits.ids_for(split))
        assert (
            prepared.output_root / "manifests" / f"{split}.json"
        ).is_file()


def test_different_split_seed_changes_fingerprint_not_source_test(tmp_path: Path) -> None:
    dataset = make_dataset(train_count=20)
    first = prepare_dataset(dataset, make_settings(tmp_path, split_seed=1))
    second = prepare_dataset(dataset, make_settings(tmp_path, split_seed=2))

    assert first.fingerprint != second.fingerprint
    assert first.splits.validation_ids != second.splits.validation_ids
    assert first.splits.test_ids == second.splits.test_ids == ("test-01", "test-02")


class _Image:
    """Stand-in for a decoded image that can be tracked for garbage collection."""


class _StreamingSplit:
    """Yields freshly built records and tracks how many images are alive at once."""

    features = {"source": "synthetic-sroie"}

    def __init__(self, keys: list[str], images: list[weakref.ref[_Image]]) -> None:
        self._keys = keys
        self._images = images
        self.peak_alive = 0

    def __len__(self) -> int:
        return len(self._keys)

    def __iter__(self):  # type: ignore[no-untyped-def]
        for key in self._keys:
            gc.collect()
            alive = sum(reference() is not None for reference in self._images)
            self.peak_alive = max(self.peak_alive, alive)
            record = make_record(key)
            image = _Image()
            self._images.append(weakref.ref(image))
            record["image"] = image
            yield record


def test_preparation_does_not_retain_decoded_images() -> None:
    images: list[weakref.ref[_Image]] = []
    train = _StreamingSplit([f"train-{index:02d}" for index in range(10)], images)
    test = _StreamingSplit(["test-01", "test-02"], images)

    prepare_dataset({"train": train, "test": test}, make_settings(Path("unused")))

    assert len(images) >= 12
    assert max(train.peak_alive, test.peak_alive) <= 2


def test_manifest_counts_labeled_spans_for_repeated_values(tmp_path: Path) -> None:
    dataset = make_dataset()
    for record in dataset["train"][:4]:  # the same total is printed twice on four receipts
        record["words"] = [*record["words"], "12.34"]
        record["bboxes"] = [*record["bboxes"], [0, 800, 50, 820]]

    prepared = prepare_dataset(dataset, make_settings(tmp_path))
    statistics = prepared.manifest["statistics"]

    assert statistics["alignment_by_field"]["total"]["ambiguous"] == 4
    assert statistics["labeled_fields_by_field"]["total"] == statistics["record_count"]
    assert statistics["labeled_spans_by_field"]["total"] == statistics["record_count"] + 4
    assert statistics["labeled_field_ratio"] == 1.0
    assert statistics["matched_field_ratio"] < statistics["labeled_field_ratio"]
