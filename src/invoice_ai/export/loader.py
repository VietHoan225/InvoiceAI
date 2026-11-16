"""Artifact loader for exported LayoutLMv3 models."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from invoice_ai.export.errors import ExportError, ExportValidationError
from invoice_ai.export.metadata import EXPORT_METADATA_FILENAME
from invoice_ai.export.runner import APPROVED_MODEL_WEIGHTS, CONFIG_FILENAME

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ExportedArtifact:
    """Loaded artifact containing model, processor, and metadata."""

    model: Any
    processor: Any
    metadata: dict[str, Any]
    output_dir: Path


def load_exported_model(
    export_dir: str | Path,
    *,
    load_weights: bool = True,
    device: str | None = None,
    model_loader: Callable[[Path], Any] | None = None,
    processor_loader: Callable[[Path], Any] | None = None,
) -> ExportedArtifact:
    """Load a standardized exported artifact for downstream inference.

    Args:
        export_dir: Path to directory containing exported model files.
        load_weights: If True, load the neural network weights into memory.
            If False, only load processor, configuration, and metadata (useful
            for lightweight validation or CPU environments without PyTorch).
        device: Optional target device (e.g. 'cpu', 'cuda').
        model_loader: Injectable callable to override model instantiation.
        processor_loader: Injectable callable to override processor instantiation.
    """
    target_dir = Path(export_dir)
    if not target_dir.is_dir():
        raise ExportValidationError(
            f"Export directory does not exist or is not a directory: {target_dir}."
        )

    config_path = target_dir / CONFIG_FILENAME
    if not config_path.is_file():
        raise ExportValidationError(
            f"Export directory is missing {CONFIG_FILENAME}: {config_path}."
        )

    metadata_path = target_dir / EXPORT_METADATA_FILENAME
    if not metadata_path.is_file():
        raise ExportValidationError(
            f"Export directory is missing {EXPORT_METADATA_FILENAME}: {metadata_path}."
        )

    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ExportValidationError(
            f"Export metadata is not valid JSON: {metadata_path}."
        ) from error

    weights_exist = any((target_dir / name).is_file() for name in APPROVED_MODEL_WEIGHTS)
    if not weights_exist:
        allowed = ", ".join(APPROVED_MODEL_WEIGHTS)
        raise ExportValidationError(
            f"Export directory is missing weights ({allowed}) in {target_dir}."
        )

    # 1. Load processor
    if processor_loader is not None:
        processor = processor_loader(target_dir)
    else:
        try:
            from transformers import LayoutLMv3Processor

            processor = LayoutLMv3Processor.from_pretrained(
                target_dir, local_files_only=True
            )
        except Exception as error:
            raise ExportError(
                f"Failed to load processor from {target_dir}: {error}."
            ) from error

    # 2. Load model
    model: Any = None
    if load_weights:
        if model_loader is not None:
            model = model_loader(target_dir)
        else:
            try:
                import torch
                from transformers import LayoutLMv3ForTokenClassification

                model = LayoutLMv3ForTokenClassification.from_pretrained(
                    target_dir, local_files_only=True
                )
                if device is not None:
                    model.to(torch.device(device))
                model.eval()
            except ImportError as error:
                raise ExportError(
                    "PyTorch and transformers modeling dependencies are required to load weights. "
                    "Install '.[modeling]' or pass load_weights=False."
                ) from error
            except Exception as error:
                raise ExportError(
                    f"Failed to load model weights from {target_dir}: {error}."
                ) from error

    return ExportedArtifact(
        model=model,
        processor=processor,
        metadata=metadata,
        output_dir=target_dir,
    )
