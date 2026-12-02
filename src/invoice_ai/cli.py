"""Top-level command-line conventions for InvoiceAI."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import replace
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
from invoice_ai.data.exclusions import parse_record_exclusions
from invoice_ai.data.ocr_files import (
    OcrFileError,
    OcrFileSource,
    apply_configured_ocr,
    fetch_ocr_files,
)
from invoice_ai.evaluation import EvaluationError, run_evaluation
from invoice_ai.export import ExportError, export_checkpoint
from invoice_ai.inference import (
    InferenceError,
    load_predictor,
    serve,
    visualize_prediction,
)
from invoice_ai.training import TrainingPipelineError, build_training_plan, run_training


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
    train_parser = commands.add_parser(
        "train",
        help="Fine-tune the token classifier with a validated training profile.",
        description="Fine-tune the token classifier with a validated training profile.",
    )
    train_parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/base.yaml"),
        help="Training YAML configuration (default: configs/base.yaml).",
    )
    train_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and print the plan without loading data, processor, or model.",
    )
    train_parser.add_argument(
        "--resume-from-checkpoint",
        type=Path,
        help="Explicit checkpoint-N directory to resume after provenance validation.",
    )
    train_parser.set_defaults(handler=_handle_train)
    evaluate_parser = commands.add_parser(
        "evaluate",
        help="Score a trained checkpoint with span and exact-match field metrics.",
        description="Score a trained checkpoint with span and exact-match field metrics.",
    )
    evaluate_parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/base.yaml"),
        help="Project YAML configuration used for training (default: configs/base.yaml).",
    )
    evaluate_parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Checkpoint directory (for example artifacts/training/baseline-t4/checkpoint-360).",
    )
    evaluate_parser.add_argument(
        "--split",
        choices=("train", "validation", "test"),
        default="validation",
        help="Prepared split to score (default: validation).",
    )
    evaluate_parser.add_argument(
        "--output-dir",
        type=Path,
        help="Report directory under an ignored output root (default: artifacts/evaluation/...).",
    )
    evaluate_parser.add_argument(
        "--skip-provenance-check",
        action="store_true",
        help="Score a checkpoint trained on different prepared data. Results may be contaminated.",
    )
    evaluate_parser.set_defaults(handler=_handle_evaluate)

    export_parser = commands.add_parser(
        "export",
        help="Export a trained checkpoint to a standardized, self-contained deployment artifact.",
    )
    export_parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Project configuration file path.",
    )
    export_parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Checkpoint directory (for example artifacts/training/baseline-t4/checkpoint-360).",
    )
    export_parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Export destination directory (under an approved output root like artifacts/...).",
    )
    export_parser.add_argument(
        "--metrics",
        type=Path,
        default=None,
        help="Optional evaluation metrics JSON to include in export metadata.",
    )
    export_parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite destination directory if it already exists.",
    )
    export_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate checkpoint and plan export actions without writing files.",
    )
    export_parser.set_defaults(handler=_handle_export)

    predict_parser = commands.add_parser(
        "predict",
        help="Extract key information from a raw invoice image.",
        description="Extract key information from a raw invoice image using an exported model.",
    )
    predict_parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="Path to exported model directory (e.g. artifacts/exported/baseline-t4).",
    )
    predict_parser.add_argument(
        "--image",
        type=Path,
        required=True,
        help="Path to invoice image file (.jpg, .png).",
    )
    predict_parser.add_argument(
        "--ocr",
        default="mock",
        help="OCR engine name ('mock', 'tesseract', or 'paddle'). Default: mock.",
    )
    predict_parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to write extraction result JSON.",
    )
    predict_parser.add_argument(
        "--visualize",
        type=Path,
        default=None,
        help="Optional path to output annotated image with bounding boxes.",
    )
    predict_parser.add_argument(
        "--device",
        default=None,
        help="Target execution device (e.g. 'cpu', 'cuda').",
    )
    predict_parser.set_defaults(handler=_handle_predict)
    serve_parser = commands.add_parser(
        "serve",
        help="Start the HTTP inference API server for the web frontend.",
        description="Start the HTTP inference API server for the web frontend.",
    )
    serve_parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host interface to bind (default: 127.0.0.1).",
    )
    serve_parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port to listen on (default: 8000).",
    )
    serve_parser.add_argument(
        "--model",
        type=Path,
        default=Path("artifacts/exported/baseline-t4"),
        help="Path to exported model directory (default: artifacts/exported/baseline-t4).",
    )
    serve_parser.set_defaults(handler=_handle_serve)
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
            EvaluationError,
            ExportError,
            InferenceError,
            OcrFileError,
            ImmutableRevisionError,
            OSError,
            TrainingPipelineError,
            ValueError,
        ) as error:
            parser.error(str(error))
    parser.print_help()
    return 0


def _handle_data_acquire(arguments: argparse.Namespace) -> int:
    config = load_config(arguments.config)
    source = DatasetSource.from_config(config)
    ocr_source = OcrFileSource.from_config(config)
    if arguments.dry_run:
        plan: dict[str, str] = dict(build_acquisition_plan(source))
        if ocr_source is not None:
            plan["ocr_repository"] = ocr_source.repository
            plan["ocr_revision"] = ocr_source.revision
            plan["ocr_directory"] = str(source.revision_root / "ocr" / ocr_source.revision)
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0

    result = acquire_dataset(source, exclusions=parse_record_exclusions(config))
    print(result.manifest_path)
    if ocr_source is not None:
        print(fetch_ocr_files(ocr_source, source.revision_root / "ocr" / ocr_source.revision))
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
    dataset, ocr_provenance = apply_configured_ocr(dataset, config, source)
    prepared = prepare_dataset(dataset, replace(settings, ocr_source=ocr_provenance))
    manifest_path = write_prepared_dataset(prepared)
    print(manifest_path)
    return 0


def _handle_evaluate(arguments: argparse.Namespace) -> int:
    config = load_config(arguments.config)
    result = run_evaluation(
        config,
        arguments.checkpoint,
        split=arguments.split,
        output_dir=arguments.output_dir,
        verify_provenance=not arguments.skip_provenance_check,
    )
    print(json.dumps(result.to_dict(), indent=2, sort_keys=True))
    return 0


def _handle_export(arguments: argparse.Namespace) -> int:
    config = load_config(arguments.config)
    result = export_checkpoint(
        config=config,
        checkpoint=arguments.checkpoint,
        output_dir=arguments.output_dir,
        metrics_path=arguments.metrics,
        force=arguments.force,
        dry_run=arguments.dry_run,
    )
    print(json.dumps(result.to_dict(), indent=2, sort_keys=True))
    return 0


def _handle_train(arguments: argparse.Namespace) -> int:
    config = load_config(arguments.config)
    if arguments.dry_run:
        result = build_training_plan(
            config,
            resume_from_checkpoint=arguments.resume_from_checkpoint,
        )
    else:
        result = run_training(
            config,
            resume_from_checkpoint=arguments.resume_from_checkpoint,
        ).to_dict()
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def _handle_predict(arguments: argparse.Namespace) -> int:
    predictor = load_predictor(
        arguments.model,
        ocr_engine_name=arguments.ocr,
        device=arguments.device,
    )
    result = predictor.predict(arguments.image)
    result_dict = result.to_dict()

    if arguments.output_json is not None:
        out_json = Path(arguments.output_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(
            json.dumps(result_dict, indent=2, sort_keys=True),
            encoding="utf-8",
        )

    if arguments.visualize is not None:
        visualize_prediction(arguments.image, result, save_path=arguments.visualize)

    print(json.dumps(result_dict, indent=2, sort_keys=True))
    return 0


def _handle_serve(arguments: argparse.Namespace) -> int:
    serve(host=arguments.host, port=arguments.port, model_dir=arguments.model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


if __name__ == "__main__":
    raise SystemExit(main())
