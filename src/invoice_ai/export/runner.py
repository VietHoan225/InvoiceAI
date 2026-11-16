"""Standardized checkpoint export runner for Milestone 8."""

from __future__ import annotations

import json
import logging
import shutil
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from invoice_ai.export.errors import ExportValidationError
from invoice_ai.export.metadata import (
    EXPORT_METADATA_FILENAME,
    build_export_metadata,
    load_metrics_report,
)
from invoice_ai.modeling.labels import ID2LABEL, LABEL2ID, NUM_LABELS
from invoice_ai.modeling.processor import LayoutLMv3Settings, load_layoutlmv3_processor
from invoice_ai.training.callbacks import RUN_METADATA_FILENAME
from invoice_ai.training.config import validate_output_directory

LOGGER = logging.getLogger(__name__)

APPROVED_MODEL_WEIGHTS = ("model.safetensors", "pytorch_model.bin")
CONFIG_FILENAME = "config.json"
STANDARD_PROCESSOR_FILES = (
    "processor_config.json",
    "preprocessor_config.json",
    "tokenizer_config.json",
    "tokenizer.json",
)


@dataclass(frozen=True, slots=True)
class ExportResult:
    """Outcome of a standardized checkpoint export."""

    checkpoint_dir: Path
    output_dir: Path
    exported_files: tuple[str, ...]
    metadata: dict[str, Any]
    dry_run: bool

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "checkpoint_dir": str(self.checkpoint_dir),
            "output_dir": str(self.output_dir),
            "exported_files": list(self.exported_files),
            "metadata": self.metadata,
            "dry_run": self.dry_run,
        }


def validate_export_output_dir(path: Path | str, *, force: bool = False) -> Path:
    """Ensure the output path is under an approved output root and handle existing dirs."""
    try:
        output_dir = validate_output_directory(path)
    except Exception as error:
        raise ExportValidationError(str(error)) from error

    if output_dir.exists():
        if output_dir.is_file():
            raise ExportValidationError(
                f"Export output destination is an existing file: {output_dir}."
            )
        if any(output_dir.iterdir()) and not force:
            raise ExportValidationError(
                f"Export output directory already exists and is not empty: {output_dir}. "
                "Use --force to overwrite."
            )
    return output_dir


def export_checkpoint(
    config: Mapping[str, Any],
    checkpoint: str | Path,
    output_dir: str | Path,
    *,
    metrics_path: str | Path | None = None,
    force: bool = False,
    dry_run: bool = False,
    processor_loader: Callable[[LayoutLMv3Settings], Any] = load_layoutlmv3_processor,
) -> ExportResult:
    """Export a trained checkpoint to a standardized, self-contained deployment artifact."""
    model_settings = LayoutLMv3Settings.from_config(config)

    checkpoint_dir = Path(checkpoint)
    if not checkpoint_dir.is_dir():
        raise ExportValidationError(
            f"Checkpoint directory does not exist or is not a directory: {checkpoint_dir}."
        )

    config_file = checkpoint_dir / CONFIG_FILENAME
    if not config_file.is_file():
        raise ExportValidationError(f"Checkpoint is missing {CONFIG_FILENAME}: {config_file}.")

    try:
        checkpoint_config = json.loads(config_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ExportValidationError(
            f"Checkpoint config is not valid JSON: {config_file}."
        ) from error

    weights_file: Path | None = None
    for name in APPROVED_MODEL_WEIGHTS:
        candidate = checkpoint_dir / name
        if candidate.is_file():
            weights_file = candidate
            break

    if weights_file is None:
        allowed = ", ".join(APPROVED_MODEL_WEIGHTS)
        raise ExportValidationError(
            f"Checkpoint has no valid weight file ({allowed}) in {checkpoint_dir}."
        )

    run_metadata: dict[str, Any] | None = None
    run_metadata_file = checkpoint_dir / RUN_METADATA_FILENAME
    if run_metadata_file.is_file():
        try:
            run_metadata = json.loads(run_metadata_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ExportValidationError(
                f"Checkpoint run metadata is unreadable: {run_metadata_file}."
            ) from error

        model_info = run_metadata.get("model", {})
        if (
            model_info.get("model_id")
            and model_info.get("model_id") != model_settings.model_id
        ):
            model_id = model_info.get("model_id")
            expected_id = model_settings.model_id
            raise ExportValidationError(
                f"Checkpoint model_id '{model_id}' does not match config '{expected_id}'."
            )

    metrics_report: dict[str, Any] | None = None
    if metrics_path is not None:
        metrics_report = load_metrics_report(Path(metrics_path))

    target_dir = validate_export_output_dir(output_dir, force=force)

    metadata = build_export_metadata(
        model_settings=model_settings,
        checkpoint_dir=checkpoint_dir,
        run_metadata=run_metadata,
        metrics_report=metrics_report,
    )

    if dry_run:
        planned_files = [
            CONFIG_FILENAME,
            weights_file.name,
            EXPORT_METADATA_FILENAME,
            *STANDARD_PROCESSOR_FILES,
        ]
        return ExportResult(
            checkpoint_dir=checkpoint_dir,
            output_dir=target_dir,
            exported_files=tuple(sorted(planned_files)),
            metadata=metadata,
            dry_run=True,
        )

    target_dir.mkdir(parents=True, exist_ok=True)

    # 1. Standardize config.json with full label mappings
    checkpoint_config["architectures"] = ["LayoutLMv3ForTokenClassification"]
    checkpoint_config["num_labels"] = NUM_LABELS
    checkpoint_config["id2label"] = {str(k): v for k, v in ID2LABEL.items()}
    checkpoint_config["label2id"] = dict(LABEL2ID)
    checkpoint_config["model_type"] = "layoutlmv3"
    (target_dir / CONFIG_FILENAME).write_text(
        json.dumps(checkpoint_config, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    # 2. Copy model weights
    dest_weights = target_dir / weights_file.name
    LOGGER.info("Copying model weights from %s to %s", weights_file, dest_weights)
    shutil.copy2(weights_file, dest_weights)

    # 3. Export processor & tokenizer
    LOGGER.info("Exporting LayoutLMv3 processor and tokenizer to %s", target_dir)
    processor = processor_loader(model_settings)
    if hasattr(processor, "save_pretrained"):
        processor.save_pretrained(target_dir)
    if hasattr(processor, "image_processor") and hasattr(
        processor.image_processor, "save_pretrained"
    ):
        processor.image_processor.save_pretrained(target_dir)

    # 4. Write export_metadata.json
    (target_dir / EXPORT_METADATA_FILENAME).write_text(
        json.dumps(metadata, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    exported_files = tuple(sorted(p.name for p in target_dir.iterdir() if p.is_file()))
    LOGGER.info("Successfully exported %d files to %s", len(exported_files), target_dir)

    return ExportResult(
        checkpoint_dir=checkpoint_dir,
        output_dir=target_dir,
        exported_files=exported_files,
        metadata=metadata,
        dry_run=False,
    )
