"""Top-level command-line conventions for InvoiceAI."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from invoice_ai import __version__
from invoice_ai.config import ConfigError, load_config
from invoice_ai.data.dataset import PreparationSettings, prepare_dataset, write_prepared_dataset
from invoice_ai.data.download import (
    AcquisitionError,
    DatasetSource,
    ImmutableRevisionError,
    acquire_dataset,
    build_acquisition_plan,
    load_huggingface_dataset,
)


def build_parser() -> argparse.ArgumentParser:
    """Build the root CLI parser.

    Milestone-specific subcommands are added only when their implementations
    exist.
    """

    parser = argparse.ArgumentParser(
        prog="invoice-ai",
        description="Invoice information extraction with LayoutLMv3.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    commands = parser.add_subparsers(dest="command")
    data_parser = commands.add_parser("data", help="Dataset acquisition and preparation commands.")
    data_commands = data_parser.add_subparsers(dest="data_command")
    acquire_parser = data_commands.add_parser(
        "acquire",
        help="Acquire and validate the configured immutable dataset revision.",
    )
    acquire_parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/base.yaml"),
        help="Project YAML configuration (default: configs/base.yaml).",
    )
    acquire_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configuration and print the acquisition plan without downloading.",
    )
    acquire_parser.set_defaults(handler=_handle_data_acquire)
    prepare_parser = data_commands.add_parser(
        "prepare",
        help="Create word-level records and deterministic split manifests.",
        description="Create word-level records and deterministic split manifests.",
    )
    prepare_parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/base.yaml"),
        help="Project YAML configuration (default: configs/base.yaml).",
    )
    prepare_parser.set_defaults(handler=_handle_data_prepare)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the root command-line interface."""

    parser = build_parser()
    arguments = parser.parse_args(argv)
    handler = getattr(arguments, "handler", None)
    if handler is not None:
        try:
            return handler(arguments)
        except (
            AcquisitionError,
            ConfigError,
            ImmutableRevisionError,
            OSError,
            ValueError,
        ) as error:
            parser.error(str(error))
    parser.print_help()
    return 0


def _handle_data_acquire(arguments: argparse.Namespace) -> int:
    config = load_config(arguments.config)
    source = DatasetSource.from_config(config)
    if arguments.dry_run:
        print(json.dumps(build_acquisition_plan(source), indent=2, sort_keys=True))
        return 0

    result = acquire_dataset(source)
    print(result.manifest_path)
    return 0


def _handle_data_prepare(arguments: argparse.Namespace) -> int:
    config = load_config(arguments.config)
    source = DatasetSource.from_config(config)
    settings = PreparationSettings.from_config(config)
    source.cache_dir.mkdir(parents=True, exist_ok=True)
    dataset = load_huggingface_dataset(
        source.repository,
        source.revision,
        source.cache_dir,
    )
    prepared = prepare_dataset(dataset, settings)
    manifest_path = write_prepared_dataset(prepared)
    print(manifest_path)
    return 0
