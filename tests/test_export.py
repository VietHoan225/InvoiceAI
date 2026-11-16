from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from invoice_ai.cli import main
from invoice_ai.export import (
    EXPORT_METADATA_FILENAME,
    ExportValidationError,
    export_checkpoint,
    load_exported_model,
)
from invoice_ai.modeling.labels import ID2LABEL, LABEL2ID, NUM_LABELS

REVISION = "cfbbbff0762e6aab37086fdd4739ad14fe7d5db4"


class DummyProcessor:
    """Mock processor for offline CPU testing."""

    def __init__(self, target_dir: Path | None = None) -> None:
        self.target_dir = target_dir
        self.image_processor = self

    def save_pretrained(self, path: Path | str) -> None:
        dest = Path(path)
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "processor_config.json").write_text("{}", encoding="utf-8")
        (dest / "preprocessor_config.json").write_text("{}", encoding="utf-8")
        (dest / "tokenizer.json").write_text("{}", encoding="utf-8")
        (dest / "tokenizer_config.json").write_text("{}", encoding="utf-8")


def make_config(tmp_path: Path) -> dict[str, Any]:
    base = yaml.safe_load(Path("configs/base.yaml").read_text(encoding="utf-8"))
    base["data"]["raw_root"] = str(tmp_path / "artifacts" / "raw")
    base["data"]["processed_root"] = str(tmp_path / "artifacts" / "processed")
    return base


def make_fake_checkpoint(
    checkpoint_dir: Path,
    *,
    weights_name: str = "model.safetensors",
    model_id: str = "microsoft/layoutlmv3-base",
    model_revision: str = REVISION,
) -> Path:
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    raw_config = {
        "architectures": ["LayoutLMv3ForTokenClassification"],
        "model_type": "layoutlmv3",
        "num_labels": 9,
    }
    (checkpoint_dir / "config.json").write_text(json.dumps(raw_config), encoding="utf-8")
    (checkpoint_dir / weights_name).write_bytes(b"dummy-weights-bytes")
    run_metadata = {
        "model": {
            "model_id": model_id,
            "model_revision": model_revision,
            "num_labels": 9,
        },
        "git": {"commit_sha": "abc1234", "dirty": False},
        "dataset": {
            "preprocessing_fingerprint": "f" * 64,
            "preprocessing_version": "lexical-bio-v2",
        },
        "training": {
            "profile": "baseline_t4",
            "effective_batch_size": 16,
            "num_train_epochs": 10,
        },
    }
    (checkpoint_dir / "run_metadata.json").write_text(
        json.dumps(run_metadata), encoding="utf-8"
    )
    return checkpoint_dir


def test_export_dry_run_does_not_create_files(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    checkpoint = make_fake_checkpoint(tmp_path / "artifacts" / "checkpoint-1")
    output_dir = tmp_path / "artifacts" / "exported" / "model-1"

    result = export_checkpoint(
        config=config,
        checkpoint=checkpoint,
        output_dir=output_dir,
        dry_run=True,
    )

    assert result.dry_run is True
    assert result.checkpoint_dir == checkpoint
    assert result.output_dir == output_dir
    assert not output_dir.exists()
    assert "config.json" in result.exported_files
    assert "model.safetensors" in result.exported_files
    assert EXPORT_METADATA_FILENAME in result.exported_files


def test_export_success_creates_standard_artifact(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    checkpoint = make_fake_checkpoint(tmp_path / "artifacts" / "checkpoint-1")
    output_dir = tmp_path / "artifacts" / "exported" / "model-1"

    result = export_checkpoint(
        config=config,
        checkpoint=checkpoint,
        output_dir=output_dir,
        processor_loader=lambda settings: DummyProcessor(),
    )

    assert result.dry_run is False
    assert output_dir.is_dir()
    assert (output_dir / "model.safetensors").read_bytes() == b"dummy-weights-bytes"

    exported_config = json.loads((output_dir / "config.json").read_text(encoding="utf-8"))
    assert exported_config["architectures"] == ["LayoutLMv3ForTokenClassification"]
    assert exported_config["num_labels"] == NUM_LABELS
    assert exported_config["id2label"] == {str(k): v for k, v in ID2LABEL.items()}
    assert exported_config["label2id"] == dict(LABEL2ID)

    metadata = json.loads((output_dir / EXPORT_METADATA_FILENAME).read_text(encoding="utf-8"))
    assert metadata["package"]["name"] == "invoice-ai"
    assert metadata["model"]["model_id"] == "microsoft/layoutlmv3-base"
    assert metadata["model"]["num_labels"] == NUM_LABELS
    assert metadata["training"]["git"]["commit_sha"] == "abc1234"
    assert metadata["inference_defaults"]["max_length"] == 512
    assert metadata["inference_defaults"]["stride"] == 128


def test_export_with_metrics_embeds_evaluation(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    checkpoint = make_fake_checkpoint(tmp_path / "artifacts" / "checkpoint-1")
    output_dir = tmp_path / "artifacts" / "exported" / "model-1"
    metrics_path = tmp_path / "artifacts" / "metrics.json"
    metrics_data = {
        "split": "validation",
        "primary_metric": {"name": "field_exact_match_f1", "value": 0.933},
        "field_exact_match": {"micro": {"f1": 0.933}},
        "receipt_count": 62,
    }
    metrics_path.write_text(json.dumps(metrics_data), encoding="utf-8")

    result = export_checkpoint(
        config=config,
        checkpoint=checkpoint,
        output_dir=output_dir,
        metrics_path=metrics_path,
        processor_loader=lambda settings: DummyProcessor(),
    )

    metadata = result.metadata
    assert "evaluation" in metadata
    assert metadata["evaluation"]["split"] == "validation"
    assert metadata["evaluation"]["primary_metric"]["value"] == 0.933
    assert metadata["evaluation"]["receipt_count"] == 62


def test_export_fails_if_checkpoint_missing_or_not_dir(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    output_dir = tmp_path / "artifacts" / "exported"

    with pytest.raises(ExportValidationError, match="does not exist or is not a directory"):
        export_checkpoint(config, tmp_path / "missing", output_dir)

    a_file = tmp_path / "a_file"
    a_file.write_text("hello", encoding="utf-8")
    with pytest.raises(ExportValidationError, match="does not exist or is not a directory"):
        export_checkpoint(config, a_file, output_dir)


def test_export_fails_missing_config_or_weights(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    chk = tmp_path / "artifacts" / "bad-chk"
    chk.mkdir(parents=True, exist_ok=True)
    output_dir = tmp_path / "artifacts" / "exported"

    with pytest.raises(ExportValidationError, match="missing config.json"):
        export_checkpoint(config, chk, output_dir)

    (chk / "config.json").write_text("{bad json", encoding="utf-8")
    with pytest.raises(ExportValidationError, match="not valid JSON"):
        export_checkpoint(config, chk, output_dir)

    (chk / "config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ExportValidationError, match="no valid weight file"):
        export_checkpoint(config, chk, output_dir)


def test_export_fails_incompatible_checkpoint_model_id(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    chk = make_fake_checkpoint(
        tmp_path / "artifacts" / "checkpoint-mismatch",
        model_id="other/layout-model",
    )
    output_dir = tmp_path / "artifacts" / "exported"

    with pytest.raises(ExportValidationError, match="does not match config"):
        export_checkpoint(config, chk, output_dir)


def test_export_fails_invalid_metrics_file(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    chk = make_fake_checkpoint(tmp_path / "artifacts" / "checkpoint-1")
    output_dir = tmp_path / "artifacts" / "exported"

    with pytest.raises(ExportValidationError, match="metrics file not found"):
        export_checkpoint(config, chk, output_dir, metrics_path=tmp_path / "no_metrics.json")

    corrupt_metrics = tmp_path / "corrupt.json"
    corrupt_metrics.write_text("{bad", encoding="utf-8")
    with pytest.raises(ExportValidationError, match="not valid JSON"):
        export_checkpoint(config, chk, output_dir, metrics_path=corrupt_metrics)


def test_export_refuses_overwrite_without_force(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    chk = make_fake_checkpoint(tmp_path / "artifacts" / "checkpoint-1")
    output_dir = tmp_path / "artifacts" / "exported" / "existing"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "old_file.txt").write_text("content", encoding="utf-8")

    with pytest.raises(ExportValidationError, match="already exists and is not empty"):
        export_checkpoint(
            config,
            chk,
            output_dir,
            processor_loader=lambda settings: DummyProcessor(),
        )

    # With force=True, it succeeds
    result = export_checkpoint(
        config,
        chk,
        output_dir,
        force=True,
        processor_loader=lambda settings: DummyProcessor(),
    )
    assert result.dry_run is False
    assert (output_dir / "model.safetensors").is_file()


def test_export_unsafe_output_directory(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    chk = make_fake_checkpoint(tmp_path / "artifacts" / "checkpoint-1")
    unsafe_dir = tmp_path / "src" / "exported"

    with pytest.raises(ExportValidationError, match="must be under an ignored output root"):
        export_checkpoint(config, chk, unsafe_dir)


def test_load_exported_model_offline(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    chk = make_fake_checkpoint(tmp_path / "artifacts" / "checkpoint-1")
    output_dir = tmp_path / "artifacts" / "exported" / "model-1"

    export_checkpoint(
        config=config,
        checkpoint=chk,
        output_dir=output_dir,
        processor_loader=lambda settings: DummyProcessor(),
    )

    artifact = load_exported_model(
        output_dir,
        load_weights=False,
        processor_loader=lambda path: DummyProcessor(path),
    )

    assert artifact.model is None
    assert artifact.processor is not None
    assert artifact.metadata["model"]["num_labels"] == 9
    assert artifact.output_dir == output_dir

    # With mock model loader
    mock_model = object()
    artifact_with_model = load_exported_model(
        output_dir,
        load_weights=True,
        model_loader=lambda path: mock_model,
        processor_loader=lambda path: DummyProcessor(path),
    )
    assert artifact_with_model.model is mock_model


def test_load_exported_model_validates_required_files(tmp_path: Path) -> None:
    nonexistent = tmp_path / "missing"
    with pytest.raises(ExportValidationError, match="does not exist"):
        load_exported_model(nonexistent)

    empty_dir = tmp_path / "artifacts" / "empty"
    empty_dir.mkdir(parents=True, exist_ok=True)
    with pytest.raises(ExportValidationError, match="missing config.json"):
        load_exported_model(empty_dir)

    (empty_dir / "config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ExportValidationError, match="missing export_metadata.json"):
        load_exported_model(empty_dir)

    (empty_dir / EXPORT_METADATA_FILENAME).write_text("{}", encoding="utf-8")
    with pytest.raises(ExportValidationError, match="missing weights"):
        load_exported_model(empty_dir)


def test_cli_export_dry_run(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config = make_config(tmp_path)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    chk = make_fake_checkpoint(tmp_path / "artifacts" / "checkpoint-1")
    output_dir = tmp_path / "artifacts" / "exported" / "cli-model"

    exit_code = main([
        "export",
        "--config",
        str(config_path),
        "--checkpoint",
        str(chk),
        "--output-dir",
        str(output_dir),
        "--dry-run",
    ])

    captured = capsys.readouterr()
    assert exit_code == 0
    parsed = json.loads(captured.out)
    assert parsed["dry_run"] is True
    assert parsed["checkpoint_dir"] == str(chk)
    assert parsed["output_dir"] == str(output_dir)
