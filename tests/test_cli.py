import pytest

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
