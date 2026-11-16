"""Provenance and inference metadata assembly for exported checkpoints."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from invoice_ai import __version__
from invoice_ai.data.alignment import ENTITY_FIELDS
from invoice_ai.export.errors import ExportValidationError
from invoice_ai.modeling.labels import ID2LABEL, LABEL2ID, LABELS, NUM_LABELS
from invoice_ai.modeling.processor import LayoutLMv3Settings

METADATA_VERSION = 1
EXPORT_METADATA_FILENAME = "export_metadata.json"


def load_metrics_report(path: Path) -> dict[str, Any]:
    """Read and validate an evaluation metrics report."""
    if not path.is_file():
        raise ExportValidationError(f"Evaluation metrics file not found: {path}.")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ExportValidationError(
            f"Evaluation metrics file is not valid JSON: {path}."
        ) from error
    if not isinstance(data, dict):
        raise ExportValidationError(f"Evaluation metrics content must be a JSON object: {path}.")
    return data


def build_export_metadata(
    *,
    model_settings: LayoutLMv3Settings,
    checkpoint_dir: Path,
    run_metadata: dict[str, Any] | None = None,
    metrics_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct standard export metadata including provenance and inference defaults."""
    metadata: dict[str, Any] = {
        "metadata_version": METADATA_VERSION,
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "package": {
            "name": "invoice-ai",
            "version": __version__,
        },
        "model": {
            "model_id": model_settings.model_id,
            "model_revision": model_settings.model_revision,
            "formulation": model_settings.formulation,
            "num_labels": NUM_LABELS,
            "labels": list(LABELS),
            "id2label": {str(k): v for k, v in ID2LABEL.items()},
            "label2id": dict(LABEL2ID),
        },
        "source_checkpoint": {
            "name": checkpoint_dir.name,
            "path": str(checkpoint_dir),
        },
        "inference_defaults": {
            "apply_ocr": False,
            "max_length": model_settings.max_length,
            "overflow_enabled": model_settings.overflow_enabled,
            "stride": model_settings.stride,
            "coordinate_box_max": 1000,
            "reading_order": "top_left_bottom_right_source_index",
            "ambiguous_policy": "label_all_occurrences",
            "entity_fields": list(ENTITY_FIELDS),
        },
    }

    if run_metadata is not None:
        metadata["training"] = {
            "git": run_metadata.get("git"),
            "environment": run_metadata.get("environment"),
            "dataset": run_metadata.get("dataset"),
            "training_hyperparameters": run_metadata.get("training"),
        }

    if metrics_report is not None:
        metadata["evaluation"] = {
            "split": metrics_report.get("split"),
            "primary_metric": metrics_report.get("primary_metric"),
            "field_exact_match": metrics_report.get("field_exact_match"),
            "span": metrics_report.get("span"),
            "receipt_count": metrics_report.get("receipt_count"),
        }

    return metadata
