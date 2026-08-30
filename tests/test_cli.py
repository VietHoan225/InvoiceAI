import json
from pathlib import Path

import pytest
import yaml

from invoice_ai import __version__
from invoice_ai.cli import build_parser, main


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
