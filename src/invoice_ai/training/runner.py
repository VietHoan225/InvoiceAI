"""Reproducible Hugging Face Trainer setup and execution."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import platform
import re
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from PIL import Image
from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR

from invoice_ai.data.dataset import PreparationSettings, PreparedDataset, prepare_dataset
from invoice_ai.data.download import DatasetSource, load_huggingface_dataset
from invoice_ai.data.ocr_files import apply_configured_ocr
from invoice_ai.logging import configure_logging
from invoice_ai.modeling import (
    IGNORE_INDEX,
    NUM_LABELS,
    LayoutLMv3Settings,
    ModelInputWindow,
    encode_processed_records,
    load_layoutlmv3_processor,
    load_token_classification_model,
)
from invoice_ai.training.callbacks import (
    RUN_METADATA_FILENAME,
    ProvenanceCallback,
    write_run_files,
)
from invoice_ai.training.collator import LayoutLMv3DataCollator
from invoice_ai.training.config import TrainingConfigurationError, TrainingSettings

LOGGER = logging.getLogger(__name__)
CHECKPOINT_PATTERN = re.compile(rf"^{PREFIX_CHECKPOINT_DIR}-([1-9][0-9]*)$")
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


class TrainingPipelineError(RuntimeError):
    """Raised when training or exact checkpoint resume cannot proceed safely."""


@dataclass(frozen=True, slots=True)
class TrainingResult:
    """Small, serializable summary of a completed Trainer run."""

    output_dir: Path
    global_step: int
    train_loss: float
    metrics: Mapping[str, Any]
    resumed_from_checkpoint: Path | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "global_step": self.global_step,
            "metrics": dict(self.metrics),
            "output_dir": str(self.output_dir),
            "resumed_from_checkpoint": (
                str(self.resumed_from_checkpoint)
                if self.resumed_from_checkpoint is not None
                else None
            ),
            "train_loss": self.train_loss,
        }


class ModelWindowDataset:
    """Minimal map-style dataset over in-memory Milestone 5 windows."""

    def __init__(self, windows: Sequence[ModelInputWindow]) -> None:
        if not windows:
            raise TrainingPipelineError("Training/evaluation windows must not be empty.")
        if not all(isinstance(window, ModelInputWindow) for window in windows):
            raise TrainingPipelineError("Every dataset item must be a ModelInputWindow.")
        self._windows = tuple(windows)

    def __len__(self) -> int:
        return len(self._windows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self._windows[index].model_inputs()


def resolve_training_settings(
    config: Mapping[str, Any],
    *,
    world_size: int | None = None,
) -> TrainingSettings:
    """Resolve runtime world size and validate the effective batch contract."""

    resolved_world_size = world_size
    if resolved_world_size is None:
        configured = config.get("training")
        if not isinstance(configured, Mapping):
            raise TrainingConfigurationError(
                "Configuration section 'training' must be a mapping."
            )
        resolved_world_size = _world_size_from_environment(configured.get("world_size"))
    return TrainingSettings.from_config(config, world_size=resolved_world_size)


def build_training_plan(
    config: Mapping[str, Any],
    *,
    resume_from_checkpoint: Path | None = None,
    world_size: int | None = None,
) -> dict[str, Any]:
    """Validate a configuration without loading datasets, processors, or models."""

    model_settings = LayoutLMv3Settings.from_config(config)
    source = DatasetSource.from_config(config)
    PreparationSettings.from_config(config)
    training = resolve_training_settings(config, world_size=world_size)
    resume = None
    if resume_from_checkpoint is not None:
        resume = validate_resume_checkpoint(
            resume_from_checkpoint,
            output_dir=training.output_dir,
        )
    return {
        "dataset": {
            "dataset_id": source.repository,
            "dataset_revision": source.revision,
            "preprocessing_fingerprint": "resolved-during-preparation",
        },
        "dry_run": True,
        "model": {
            "model_id": model_settings.model_id,
            "model_revision": model_settings.model_revision,
            "num_labels": NUM_LABELS,
        },
        "network_or_model_loading_performed": False,
        "resume_from_checkpoint": str(resume) if resume is not None else None,
        "training": training.to_dict(),
    }


def training_argument_values(settings: TrainingSettings) -> dict[str, Any]:
    """Map validated settings to the installed Transformers 5 TrainingArguments API."""

    if not isinstance(settings, TrainingSettings):
        raise TrainingConfigurationError("settings must be TrainingSettings.")
    return {
        "bf16": settings.bf16,
        "data_seed": settings.seed,
        "dataloader_num_workers": settings.dataloader_num_workers,
        "dataloader_pin_memory": not settings.use_cpu,
        "do_eval": True,
        "do_train": True,
        "eval_strategy": settings.evaluation_strategy,
        "fp16": settings.fp16,
        "full_determinism": settings.full_determinism,
        "gradient_accumulation_steps": settings.gradient_accumulation_steps,
        "gradient_checkpointing": settings.gradient_checkpointing,
        "learning_rate": settings.learning_rate,
        "logging_steps": settings.logging_steps,
        "logging_strategy": settings.logging_strategy,
        "lr_scheduler_type": settings.lr_scheduler_type,
        "max_grad_norm": settings.max_grad_norm,
        "num_train_epochs": settings.num_train_epochs,
        "output_dir": str(settings.output_dir),
        "per_device_eval_batch_size": settings.per_device_eval_batch_size,
        "per_device_train_batch_size": settings.per_device_train_batch_size,
        "report_to": settings.report_to,
        "save_strategy": settings.save_strategy,
        "seed": settings.seed,
        "use_cpu": settings.use_cpu,
        "warmup_steps": settings.warmup_ratio,
        "weight_decay": settings.weight_decay,
    }


def build_training_arguments(settings: TrainingSettings) -> Any:
    """Construct Hugging Face TrainingArguments from validated settings."""

    try:
        from transformers import TrainingArguments
    except ImportError as error:
        raise TrainingPipelineError(
            "Transformers training support is unavailable; install the modeling extra."
        ) from error
    return TrainingArguments(**training_argument_values(settings))


def build_trainer(
    settings: TrainingSettings,
    *,
    model: Any,
    train_dataset: Any,
    eval_dataset: Any,
    data_collator: Any,
    callbacks: Sequence[Any] = (),
) -> Any:
    """Construct Trainer while leaving optimizer and linear scheduler ownership to it."""

    try:
        from transformers import Trainer
    except ImportError as error:
        raise TrainingPipelineError(
            "Hugging Face Trainer is unavailable; install the modeling extra."
        ) from error
    return Trainer(
        model=model,
        args=build_training_arguments(settings),
        data_collator=data_collator,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        compute_metrics=None,
        callbacks=list(callbacks),
    )


def build_run_metadata(
    config: Mapping[str, Any],
    *,
    preprocessing_fingerprint: str,
    training_settings: TrainingSettings,
    repository_root: Path | None = None,
) -> dict[str, Any]:
    """Build deterministic run provenance without timestamps or generated metrics."""

    if not isinstance(config, Mapping):
        raise TrainingPipelineError("Resolved configuration must be a mapping.")
    if not SHA256_PATTERN.fullmatch(preprocessing_fingerprint):
        raise TrainingPipelineError(
            "Preprocessing fingerprint must be a lowercase SHA-256 digest."
        )
    model = config.get("model")
    data = config.get("data")
    preparation = config.get("preparation")
    if not all(isinstance(section, Mapping) for section in (model, data, preparation)):
        raise TrainingPipelineError(
            "Resolved configuration requires model, data, and preparation mappings."
        )
    canonical_config = json.dumps(
        config,
        separators=(",", ":"),
        sort_keys=True,
    )
    return {
        "configuration_sha256": hashlib.sha256(canonical_config.encode("utf-8")).hexdigest(),
        "dataset": {
            "dataset_id": data["dataset_id"],
            "dataset_revision": data["dataset_revision"],
            "preprocessing_fingerprint": preprocessing_fingerprint,
            "preprocessing_version": preparation["preprocessing_version"],
        },
        "environment": {
            "packages": _package_versions(
                ("accelerate", "datasets", "invoice-ai", "torch", "transformers")
            ),
            "platform": platform.platform(),
            "python": platform.python_version(),
        },
        "git": _git_provenance(repository_root),
        "metadata_version": 1,
        "model": {
            "model_id": model["model_id"],
            "model_revision": model["model_revision"],
            "num_labels": len(model["labels"]),
        },
        "training": training_settings.to_dict(),
    }


def validate_resume_checkpoint(
    checkpoint_path: Path,
    *,
    output_dir: Path,
    expected_metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Validate one explicit checkpoint and optional provenance compatibility."""

    checkpoint = Path(checkpoint_path)
    output = Path(output_dir)
    if not checkpoint.is_dir():
        raise TrainingPipelineError(
            f"Requested resume checkpoint does not exist: {checkpoint}."
        )
    if CHECKPOINT_PATTERN.fullmatch(checkpoint.name) is None:
        raise TrainingPipelineError(
            "Resume path must name an explicit checkpoint-N directory."
        )
    if checkpoint.resolve().parent != output.resolve():
        raise TrainingPipelineError(
            "Resume checkpoint must be a direct child of the configured output directory."
        )
    trainer_state = checkpoint / "trainer_state.json"
    if not trainer_state.is_file():
        raise TrainingPipelineError(
            f"Resume checkpoint is missing Trainer state: {trainer_state}."
        )
    if expected_metadata is not None:
        metadata_path = checkpoint / RUN_METADATA_FILENAME
        if not metadata_path.is_file():
            raise TrainingPipelineError(
                f"Resume checkpoint is missing run metadata: {metadata_path}."
            )
        try:
            stored = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise TrainingPipelineError(
                f"Resume checkpoint metadata is unreadable: {metadata_path}."
            ) from error
        for key in ("configuration_sha256", "dataset", "git", "model", "training"):
            if stored.get(key) != expected_metadata.get(key):
                raise TrainingPipelineError(
                    f"Resume checkpoint metadata does not match current {key}."
                )
    return checkpoint


def run_training(
    config: Mapping[str, Any],
    *,
    resume_from_checkpoint: Path | None = None,
    dataset_loader: Callable[[str, str, Path], Mapping[str, Any]] | None = None,
    processor_loader: Callable[[LayoutLMv3Settings], Any] | None = None,
    model_loader: Callable[[LayoutLMv3Settings], Any] | None = None,
    repository_root: Path | None = None,
) -> TrainingResult:
    """Run deterministic preprocessing, encoding, Trainer training, and checkpointing."""

    model_settings = LayoutLMv3Settings.from_config(config)
    source = DatasetSource.from_config(config)
    preparation = PreparationSettings.from_config(config)
    training = resolve_training_settings(config)
    checkpoint = None
    if resume_from_checkpoint is not None:
        checkpoint = validate_resume_checkpoint(
            resume_from_checkpoint,
            output_dir=training.output_dir,
        )
    else:
        _ensure_fresh_output_directory(training.output_dir)

    logging_config = config.get("logging")
    if not isinstance(logging_config, Mapping):
        raise TrainingPipelineError("Configuration section 'logging' must be a mapping.")
    configure_logging(str(logging_config.get("level", "INFO")))
    LOGGER.info(
        "Training profile=%s effective_batch_size=%d world_size=%d",
        training.profile,
        training.effective_batch_size,
        training.world_size,
    )
    _validate_training_runtime(training)

    source.cache_dir.mkdir(parents=True, exist_ok=True)
    load_dataset = dataset_loader or load_huggingface_dataset
    source_dataset = load_dataset(source.repository, source.revision, source.cache_dir)
    source_dataset, ocr_provenance = apply_configured_ocr(source_dataset, config, source)
    prepared = prepare_dataset(source_dataset, replace(preparation, ocr_source=ocr_provenance))

    resolved_config = _resolve_run_config(config, training)
    metadata = build_run_metadata(
        resolved_config,
        preprocessing_fingerprint=prepared.fingerprint,
        training_settings=training,
        repository_root=repository_root,
    )
    if checkpoint is not None:
        validate_resume_checkpoint(
            checkpoint,
            output_dir=training.output_dir,
            expected_metadata=metadata,
        )
    write_run_files(training.output_dir, metadata, resolved_config)

    _set_deterministic_seed(training)
    load_processor = processor_loader or load_layoutlmv3_processor
    load_model = model_loader or load_token_classification_model
    processor = load_processor(model_settings)
    model = load_model(model_settings)

    images = _LazyImageLookup(source_dataset)
    train_windows = _encode_split(
        prepared,
        "train",
        images=images,
        processor=processor,
        model_settings=model_settings,
    )
    validation_windows = _encode_split(
        prepared,
        "validation",
        images=images,
        processor=processor,
        model_settings=model_settings,
    )
    collator = LayoutLMv3DataCollator(
        tokenizer=processor.tokenizer,
        label_pad_token_id=IGNORE_INDEX,
    )
    trainer = build_trainer(
        training,
        model=model,
        train_dataset=ModelWindowDataset(train_windows),
        eval_dataset=ModelWindowDataset(validation_windows),
        data_collator=collator,
        callbacks=(ProvenanceCallback(metadata, resolved_config),),
    )
    train_output = trainer.train(
        resume_from_checkpoint=str(checkpoint) if checkpoint is not None else None
    )
    metrics = dict(train_output.metrics)
    train_loss = float(metrics.get("train_loss", math.nan))
    if not math.isfinite(train_loss):
        raise TrainingPipelineError("Trainer returned a non-finite training loss.")
    trainer.save_metrics("train", metrics)
    trainer.save_state()
    return TrainingResult(
        output_dir=training.output_dir,
        global_step=int(trainer.state.global_step),
        train_loss=train_loss,
        metrics=metrics,
        resumed_from_checkpoint=checkpoint,
    )


def _encode_split(
    prepared: PreparedDataset,
    split: str,
    *,
    images: _LazyImageLookup,
    processor: Any,
    model_settings: LayoutLMv3Settings,
) -> tuple[ModelInputWindow, ...]:
    records = prepared.records_for(split)
    missing = [record.document_id for record in records if record.document_id not in images]
    if missing:
        raise TrainingPipelineError(
            f"Source images are missing for {split} documents: {missing}."
        )
    return encode_processed_records(
        processor,
        ((record, images[record.document_id]) for record in records),
        model_settings,
    )


class _LazyImageLookup:
    """Decodes one source image per access so that no full set is held in memory.

    The decoded SROIE images need far more memory than the encoded windows, so each
    image is fetched only while its record is encoded and then released.
    """

    def __init__(self, source_dataset: Mapping[str, Any]) -> None:
        self._locations: dict[str, tuple[Any, int]] = {}
        for source_split in ("train", "test"):
            records = source_dataset.get(source_split)
            if records is None:
                raise TrainingPipelineError(
                    f"Source dataset is missing required split '{source_split}'."
                )
            for index, document_id in enumerate(_split_keys(records)):
                if not isinstance(document_id, str):
                    raise TrainingPipelineError(
                        "Each source record must expose a string key."
                    )
                if document_id in self._locations:
                    raise TrainingPipelineError(f"Duplicate source document ID '{document_id}'.")
                self._locations[document_id] = (records, index)

    def __contains__(self, document_id: object) -> bool:
        return document_id in self._locations

    def __getitem__(self, document_id: str) -> Image.Image:
        records, index = self._locations[document_id]
        record = records[index]
        image = record.get("image") if isinstance(record, Mapping) else None
        if not isinstance(image, Image.Image):
            raise TrainingPipelineError(
                f"Source record '{document_id}' must expose a PIL image."
            )
        return image


def _split_keys(records: Any) -> list[Any]:
    if hasattr(records, "column_names"):
        return list(records["key"])
    return [record.get("key") if isinstance(record, Mapping) else None for record in records]


def _ensure_fresh_output_directory(output_dir: Path) -> None:
    if not output_dir.exists():
        return
    if not output_dir.is_dir():
        raise TrainingPipelineError(
            f"Configured training output is not a directory: {output_dir}."
        )
    if any(output_dir.iterdir()):
        raise TrainingPipelineError(
            "Configured training output directory is not empty; choose a new output_dir "
            "or pass an explicit --resume-from-checkpoint."
        )


def _validate_training_runtime(settings: TrainingSettings) -> None:
    try:
        import torch
    except ImportError as error:
        raise TrainingPipelineError(
            "PyTorch and Accelerate are required for training; install the modeling extra."
        ) from error

    if settings.device != "t4":
        return
    if not torch.cuda.is_available():
        raise TrainingPipelineError("The T4 profile requires an available CUDA device.")
    device_name = str(torch.cuda.get_device_name(0))
    if "T4" not in device_name.upper():
        raise TrainingPipelineError(
            f"The T4 profile requires a Tesla T4 GPU; detected '{device_name}'."
        )


def _resolve_run_config(
    config: Mapping[str, Any],
    settings: TrainingSettings,
) -> dict[str, Any]:
    try:
        resolved = json.loads(json.dumps(config, sort_keys=True))
    except (TypeError, ValueError) as error:
        raise TrainingPipelineError(
            "Resolved configuration must contain only JSON-compatible values."
        ) from error
    if not isinstance(resolved, dict):
        raise TrainingPipelineError("Resolved configuration must be a mapping.")
    resolved["training"] = settings.to_dict()
    return resolved


def _set_deterministic_seed(settings: TrainingSettings) -> None:
    from transformers import enable_full_determinism, set_seed

    if settings.full_determinism:
        enable_full_determinism(settings.seed)
    else:
        set_seed(settings.seed)


def _world_size_from_environment(configured: Any) -> int:
    raw = os.environ.get("WORLD_SIZE")
    if raw is None:
        if isinstance(configured, bool) or not isinstance(configured, int):
            raise TrainingConfigurationError("training.world_size must be an integer.")
        return configured
    try:
        value = int(raw)
    except ValueError as error:
        raise TrainingConfigurationError("WORLD_SIZE must be a positive integer.") from error
    if value <= 0:
        raise TrainingConfigurationError("WORLD_SIZE must be a positive integer.")
    return value


def _package_versions(names: Sequence[str]) -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    return versions


def _git_provenance(repository_root: Path | None) -> dict[str, Any]:
    root = Path.cwd() if repository_root is None else Path(repository_root)
    try:
        commit = subprocess.run(
            ("git", "-C", str(root), "rev-parse", "HEAD"),
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ("git", "-C", str(root), "status", "--porcelain"),
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
    except (OSError, subprocess.CalledProcessError):
        return {"commit_sha": None, "dirty": None}
    if re.fullmatch(r"[0-9a-f]{40}", commit) is None:
        return {"commit_sha": None, "dirty": dirty}
    return {"commit_sha": commit, "dirty": dirty}
