"""Top-level command-line conventions for InvoiceAI."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from invoice_ai import __version__


def build_parser() -> argparse.ArgumentParser:
    """Build the root CLI parser.

    Milestone-specific subcommands are added only when their implementations
    exist. The foundation CLI deliberately exposes help and version only.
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
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the root command-line interface."""

    parser = build_parser()
    parser.parse_args(argv)
    parser.print_help()
    return 0
