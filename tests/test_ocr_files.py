from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from invoice_ai.config import ConfigError
from invoice_ai.data.dataset import PreparationSettings, prepare_dataset
from invoice_ai.data.download import DatasetSource
from invoice_ai.data.ocr_files import (
    OcrFileError,
    OcrFileSource,
    apply_configured_ocr,
    fetch_ocr_files,
    overlay_intact_words,
    parse_box_file,
)

REVISION = "bffe40c26759f3376ec2b3ae9031dbba54cd587c"
OCR_REVISION = "27be4271b251c256f695acbade9a801bffe85994"

ADDRESS = "1 Main Street, Springfield, State"
ADDRESS_LINE = "1,2,30,2,30,9,1,9,1 Main Street, Springfield, State"
BOXES = [[0, 700, 120, 720], [0, 500, 100, 520], [0, 300, 180, 320], [0, 100, 160, 120]]


class FakeSplit(list[dict[str, Any]]):
    features = {"source": "synthetic-sroie"}


class ColumnarSplit(FakeSplit):
    """Mimics the Hugging Face column access used to read keys and boxes cheaply."""

    column_names = ["key", "words", "bboxes"]

    def __getitem__(self, item):  # type: ignore[no-untyped-def]
        if isinstance(item, str):
            return [record[item] for record in self]
        return super().__getitem__(item)


def make_record(key: str) -> dict[str, Any]:
    """A record whose address line was cut at the first comma, like the real dataset."""

    return {
        "image": object(),
        "key": key,
        "image_size": {"width": 600, "height": 900},
        "entities": {
            "company": "Example Store",
            "address": ADDRESS,
            "date": "2026-09-03",
            "total": "12.34",
        },
        "words": ["TOTAL: 12.34", "2026/09/03", "1 Main Street", "Example Store"],
        "bboxes": [list(box) for box in BOXES],
    }


def box_file(*, address_text: str = ADDRESS) -> str:
    rows = [
        ("TOTAL: 12.34", BOXES[0]),
        ("2026/09/03", BOXES[1]),
        (address_text, BOXES[2]),
        ("Example Store", BOXES[3]),
    ]
    return "\n".join(
        f"{x0},{y0},{x1},{y0},{x1},{y1},{x0},{y1},{text}" for text, (x0, y0, x1, y1) in rows
    )


def box_lines(count: int = 10) -> list[Any]:
    return [parse_box_file(box_file(), context=f"{i:03d}.csv") for i in range(count)]


def make_dataset(split_type: type[FakeSplit] = FakeSplit, count: int = 10) -> dict[str, Any]:
    return {
        "train": split_type([make_record(f"train-{i:02d}") for i in range(count)]),
        "test": split_type([make_record("test-01"), make_record("test-02")]),
    }


def ocr_config(**changes: Any) -> dict[str, Any]:
    block = {
        "kind": "sroie_task1_box_files",
        "repository": "https://example.invalid/sroie.git",
        "revision": OCR_REVISION,
        "box_directory": "data/box",
        "split": "train",
    }
    block.update(changes)
    return {"data": {"ocr_source": block}}


def fake_git(sha: str = OCR_REVISION, files: int = 10) -> tuple[Any, list[list[str]]]:
    calls: list[list[str]] = []

    def run(arguments: Any, cwd: Path) -> str:
        calls.append(list(arguments))
        if arguments[0] == "init":
            (cwd / ".git").mkdir()
        if arguments[0] == "checkout":
            target = cwd / "data" / "box"
            target.mkdir(parents=True)
            for index in range(files):
                (target / f"{index:03d}.csv").write_text(box_file(), encoding="utf-8")
        if arguments[:2] == ["rev-parse", "HEAD"]:
            return sha + "\n"
        return ""

    return run, calls


def make_settings(tmp_path: Path, **changes: Any) -> PreparationSettings:
    values: dict[str, Any] = {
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
    return PreparationSettings(**values)


def test_parse_keeps_commas_inside_the_text() -> None:
    lines = parse_box_file(box_file() + "\n\n", context="x.csv")

    assert [line.text for line in lines][2] == ADDRESS
    assert lines[2].box == (0, 300, 180, 320)
    assert len(lines) == 4


@pytest.mark.parametrize(
    "content, message",
    [
        ("1,2,3,4,5,6,7,8", "expected 8 coordinates"),
        ("a,2,3,4,5,6,7,8,text", "must be integers"),
        ("1,2,3,4,5,6,7,8,   ", "must not be empty"),
        ("\n  \n", "no OCR lines"),
    ],
)
def test_parse_rejects_malformed_lines(content: str, message: str) -> None:
    with pytest.raises(OcrFileError, match=message):
        parse_box_file(content, context="x.csv")


def test_source_is_optional_and_validated() -> None:
    assert OcrFileSource.from_config({"data": {}}) is None
    source = OcrFileSource.from_config(ocr_config())
    assert source is not None and source.revision == OCR_REVISION

    for changes, message in [
        ({"kind": "other"}, "kind"),
        ({"revision": "main"}, "40-character"),
        ({"box_directory": "../box"}, "inside the repository"),
        ({"box_directory": "/abs"}, "inside the repository"),
        ({"split": "all"}, "split"),
        ({"surprise": 1}, "Unknown"),
    ]:
        with pytest.raises((ConfigError, ValueError), match=message):
            OcrFileSource.from_config(ocr_config(**changes))


def test_fetch_uses_pinned_revision_and_is_reused(tmp_path: Path) -> None:
    source = OcrFileSource.from_config(ocr_config())
    assert source is not None
    git, calls = fake_git()
    destination = tmp_path / "ocr" / OCR_REVISION

    box_path = fetch_ocr_files(source, destination, git=git)

    assert sorted(path.name for path in box_path.glob("*.csv"))[0] == "000.csv"
    assert not (destination / ".git").exists()
    assert ["fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", OCR_REVISION] in calls
    count = len(calls)
    assert fetch_ocr_files(source, destination, git=git) == box_path
    assert len(calls) == count  # second call is offline


def test_fetch_rejects_a_different_revision(tmp_path: Path) -> None:
    source = OcrFileSource.from_config(ocr_config())
    assert source is not None
    git, _ = fake_git(sha="f" * 40)

    with pytest.raises(OcrFileError, match="does not match pinned"):
        fetch_ocr_files(source, tmp_path / "ocr" / OCR_REVISION, git=git)
    assert not (tmp_path / "ocr" / OCR_REVISION).exists()


@pytest.mark.parametrize("split_type", [FakeSplit, ColumnarSplit])
def test_overlay_replaces_only_words_and_stays_lazy(split_type: type[FakeSplit]) -> None:
    split = split_type([make_record(f"train-{i:02d}") for i in range(10)])

    overlay, differences = overlay_intact_words(split, box_lines(), split_name="train")

    assert differences == 0 and len(overlay) == 10
    record = overlay[3]
    assert record["words"][2] == ADDRESS
    assert record["bboxes"] == split[3]["bboxes"] and record["key"] == "train-03"
    assert split[3]["words"][2] == "1 Main Street"  # source untouched
    assert [item["key"] for item in overlay][:2] == ["train-00", "train-01"]


def test_overlay_rejects_wrong_counts_and_boxes() -> None:
    split = FakeSplit([make_record(f"train-{i:02d}") for i in range(10)])

    with pytest.raises(OcrFileError, match="10 records but 9 OCR files"):
        overlay_intact_words(split, box_lines(9), split_name="train")

    shifted = box_lines()
    shifted[4] = parse_box_file(
        box_file().replace("0,300,180,300,180,320", "0,300,181,300,181,320"), context="x"
    )
    with pytest.raises(OcrFileError, match="record 4 .*different box"):
        overlay_intact_words(split, shifted, split_name="train")

    short = box_lines()
    short[2] = short[2][:3]
    with pytest.raises(OcrFileError, match="3 OCR lines but the dataset has 4"):
        overlay_intact_words(split, short, split_name="train")


def test_overlay_tolerates_rare_text_differences_but_not_many() -> None:
    records = [make_record(f"train-{i:03d}") for i in range(100)]
    files = [parse_box_file(box_file(), context=f"{i}.csv") for i in range(100)]
    files[7] = parse_box_file(box_file().replace("Example Store", "Example Stoor"), context="x")

    _, differences = overlay_intact_words(FakeSplit(records), files, split_name="train")
    assert differences == 1

    for index in range(10):
        files[index] = parse_box_file(box_file().replace("Example Store", "Other"), context="x")
    with pytest.raises(OcrFileError, match="wrong receipts"):
        overlay_intact_words(FakeSplit(records), files, split_name="train")


def test_apply_configured_ocr_records_provenance(tmp_path: Path) -> None:
    git, _ = fake_git()
    source = DatasetSource("jsdnrs/ICDAR2019-SROIE", REVISION, tmp_path / "raw")

    dataset, provenance = apply_configured_ocr(make_dataset(), ocr_config(), source, git=git)

    assert provenance is not None
    assert (provenance.file_count, provenance.text_differences) == (10, 0)
    assert len(provenance.files_sha256) == 64
    assert dataset["train"][0]["words"][2] == ADDRESS
    assert dataset["test"][0]["words"][2] == "1 Main Street"  # no files for test

    unchanged, none = apply_configured_ocr(make_dataset(), {"data": {}}, source, git=git)
    assert none is None and unchanged["train"][0]["words"][2] == "1 Main Street"

    with pytest.raises(OcrFileError, match="no split 'train'"):
        apply_configured_ocr({"test": make_dataset()["test"]}, ocr_config(), source, git=git)


def test_intact_text_lets_comma_addresses_align(tmp_path: Path) -> None:
    git, _ = fake_git()
    source = DatasetSource("jsdnrs/ICDAR2019-SROIE", REVISION, tmp_path / "raw")
    cut = prepare_dataset(make_dataset(), make_settings(tmp_path))
    dataset, provenance = apply_configured_ocr(make_dataset(), ocr_config(), source, git=git)

    intact = prepare_dataset(dataset, make_settings(tmp_path, ocr_source=provenance))

    def address_status(prepared: Any) -> set[str]:
        return {
            audit.status.value
            for record in prepared.records
            if record.source_split == "train"
            for audit in record.alignment_audit
            if audit.field == "address"
        }

    assert address_status(cut) == {"unmatched"}
    assert address_status(intact) == {"matched"}
    assert intact.fingerprint != cut.fingerprint
    assert intact.manifest["splits"]["train"]["ocr_text_source"] == "sroie_task1_box_files"
    assert intact.manifest["splits"]["test"]["ocr_text_source"] == "dataset_words"
    inputs = intact.manifest["fingerprint_inputs"]["dataset"]["ocr_source"]
    assert inputs["revision"] == OCR_REVISION and inputs["text_differences"] == 0
