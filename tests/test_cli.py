import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import yaml

from invoice_ai import __version__
from invoice_ai.cli import build_parser, main

REVISION = "bffe40c26759f3376ec2b3ae9031dbba54cd587c"


def make_synthetic_record(key: str) -> dict[str, object]:
    return {
        "image": object(),
        "key": key,
        "image_size": {"width": 100, "height": 200},
        "entities": {
            "company": "Store",
            "address": "Road",
            "date": "2026-09-03",
            "total": "1.00",
        },
        "words": ["Store", "Road", "2026-09-03", "1.00"],
        "bboxes": [
            [0, 0, 20, 10],
            [0, 20, 20, 30],
            [0, 40, 50, 50],
            [0, 60, 20, 70],
        ],
    }


def test_parser_uses_project_command_name() -> None:
    parser = build_parser()

    assert parser.prog == "invoice-ai"


def test_main_without_arguments_prints_help(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = main([])

    captured = capsys.readouterr()
    assert exit_code == 0
    assert "Invoice information extraction with LayoutLMv3" in captured.out


def test_version_flag(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as error:
        main(["--version"])

    captured = capsys.readouterr()
    assert error.value.code == 0
    assert captured.out.strip() == f"invoice-ai {__version__}"


def test_data_acquire_help(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as error:
        main(["data", "acquire", "--help"])

    captured = capsys.readouterr()
    assert error.value.code == 0
    assert "--dry-run" in captured.out


def test_train_help_exposes_dry_run_and_explicit_resume(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as error:
        main(["train", "--help"])

    captured = capsys.readouterr()
    assert error.value.code == 0
    assert "--dry-run" in captured.out
    assert "--resume-from-checkpoint" in captured.out


def test_train_dry_run_prints_offline_validated_plan(
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = main(["train", "--config", "configs/debug_cpu.yaml", "--dry-run"])

    output = json.loads(capsys.readouterr().out)
    assert exit_code == 0
    assert output["dry_run"] is True
    assert output["network_or_model_loading_performed"] is False
    assert output["training"]["device"] == "cpu"
    assert output["training"]["effective_batch_size"] == 2


def test_train_command_delegates_to_runner(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: dict[str, object] = {}
    expected = {"global_step": 3, "train_loss": 0.5}

    def fake_run(config: dict[str, object], *, resume_from_checkpoint: Path | None) -> object:
        calls["config"] = config
        calls["resume"] = resume_from_checkpoint
        return SimpleNamespace(to_dict=lambda: expected)

    monkeypatch.setattr("invoice_ai.cli.run_training", fake_run)

    exit_code = main(["train", "--config", "configs/debug_cpu.yaml"])

    assert exit_code == 0
    assert json.loads(capsys.readouterr().out) == expected
    assert calls["resume"] is None
    assert isinstance(calls["config"], dict)


def test_data_prepare_help_describes_word_level_manifests(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as error:
        main(["data", "prepare", "--help"])

    captured = capsys.readouterr()
    assert error.value.code == 0
    assert "word-level records" in captured.out
    assert "--config" in captured.out


def test_data_prepare_uses_injected_source_and_writes_ignored_outputs(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = yaml.safe_load(Path("configs/base.yaml").read_text(encoding="utf-8"))
    config["data"]["raw_root"] = str(tmp_path / "raw")
    config["data"]["processed_root"] = str(tmp_path / "processed")
    config["data"]["excluded_records"] = []
    config["data"].pop("ocr_source")
    config["preparation"]["split"]["validation_ratio"] = 0.5
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    dataset = {
        "train": [make_synthetic_record("train-2"), make_synthetic_record("train-1")],
        "test": [make_synthetic_record("test-1")],
    }
    monkeypatch.setattr(
        "invoice_ai.cli.load_huggingface_dataset",
        lambda repository, revision, cache_dir: dataset,
    )

    exit_code = main(["data", "prepare", "--config", str(config_path)])

    manifest_path = Path(capsys.readouterr().out.strip())
    assert exit_code == 0
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["dataset"]["revision"] == REVISION
    assert manifest["splits"]["test"]["document_ids"] == ["test-1"]


def test_data_acquire_dry_run_does_not_create_raw_directory(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config = yaml.safe_load(Path("configs/base.yaml").read_text(encoding="utf-8"))
    raw_root = tmp_path / "raw"
    config["data"]["raw_root"] = str(raw_root)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    exit_code = main(
        ["data", "acquire", "--config", str(config_path), "--dry-run"]
    )

    output = json.loads(capsys.readouterr().out)
    assert exit_code == 0
    assert output["dataset_revision"] == config["data"]["dataset_revision"]
    assert not raw_root.exists()


def test_predict_help(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as error:
        main(["predict", "--help"])

    captured = capsys.readouterr()
    assert error.value.code == 0
    assert "--model" in captured.out
    assert "--image" in captured.out
    assert "--ocr" in captured.out
    assert "--output-json" in captured.out
    assert "--visualize" in captured.out


def test_predict_execution(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from PIL import Image

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    image_path = tmp_path / "invoice.jpg"
    Image.new("RGB", (100, 100), color="white").save(image_path)

    output_json = tmp_path / "result.json"
    visualize_path = tmp_path / "annotated.jpg"

    mock_result = SimpleNamespace(
        to_dict=lambda: {
            "entities": {"company": "TEST STORE", "address": None, "date": None, "total": "10.00"},
            "confidence": {"company": 0.99, "address": None, "date": None, "total": 0.95},
            "spans": [],
            "ocr_word_count": 2,
        }
    )

    mock_predictor = MagicMock()
    mock_predictor.predict.return_value = mock_result

    monkeypatch.setattr(
        "invoice_ai.cli.load_predictor",
        lambda *args, **kwargs: mock_predictor,
    )
    mock_visualize = MagicMock()
    monkeypatch.setattr(
        "invoice_ai.cli.visualize_prediction",
        mock_visualize,
    )

    exit_code = main(
        [
            "predict",
            "--model",
            str(model_dir),
            "--image",
            str(image_path),
            "--output-json",
            str(output_json),
            "--visualize",
            str(visualize_path),
        ]
    )

    assert exit_code == 0
    captured = capsys.readouterr()
    stdout_json = json.loads(captured.out)
    assert stdout_json["entities"]["company"] == "TEST STORE"

    assert output_json.is_file()
    saved_json = json.loads(output_json.read_text(encoding="utf-8"))
    assert saved_json == stdout_json

    mock_visualize.assert_called_once_with(
        image_path,
        mock_result,
        save_path=visualize_path,
    )
