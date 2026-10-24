"""Validated, reproducible training configuration for Milestone 6."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from numbers import Integral, Real
from pathlib import Path
from typing import Any

from invoice_ai.config import ConfigError

SUPPORTED_DEVICES = frozenset({"cpu", "t4"})
SUPPORTED_INTERVAL_STRATEGIES = frozenset({"epoch", "steps"})
GENERATED_OUTPUT_ROOTS = frozenset(
    {"artifacts", "checkpoints", "logs", "outputs", "runs"}
)


class TrainingConfigurationError(ConfigError):
    """Raised when training configuration violates the Milestone 6 contract."""


@dataclass(frozen=True, slots=True)
class TrainingSettings:
    """Validated Trainer settings and effective-batch contract."""

    profile: str
    device: str
    output_dir: Path
    per_device_train_batch_size: int
    per_device_eval_batch_size: int
    gradient_accumulation_steps: int
    expected_effective_batch_size: int
    world_size: int
    learning_rate: float
    weight_decay: float
    warmup_ratio: float
    num_train_epochs: float
    fp16: bool
    bf16: bool
    gradient_checkpointing: bool
    max_grad_norm: float
    lr_scheduler_type: str
    evaluation_strategy: str
    save_strategy: str
    logging_strategy: str
    logging_steps: int
    seed: int
    full_determinism: bool
    dataloader_num_workers: int
    report_to: str

    def __post_init__(self) -> None:
        if not isinstance(self.profile, str) or not self.profile.strip():
            raise TrainingConfigurationError("training.profile must be a non-empty string.")
        if self.device not in SUPPORTED_DEVICES:
            raise TrainingConfigurationError("training.device must be 'cpu' or 't4'.")
        object.__setattr__(self, "output_dir", validate_output_directory(self.output_dir))

        for name, value in (
            ("per_device_train_batch_size", self.per_device_train_batch_size),
            ("per_device_eval_batch_size", self.per_device_eval_batch_size),
            ("gradient_accumulation_steps", self.gradient_accumulation_steps),
            ("effective_batch_size", self.expected_effective_batch_size),
            ("world_size", self.world_size),
            ("logging_steps", self.logging_steps),
        ):
            _require_positive_integer(value, f"training.{name}")
        _require_non_negative_integer(
            self.dataloader_num_workers,
            "training.dataloader_num_workers",
        )
        _require_integer(self.seed, "training.seed")

        _require_positive_finite(self.learning_rate, "training.learning_rate")
        _require_non_negative_finite(self.weight_decay, "training.weight_decay")
        _require_positive_finite(self.max_grad_norm, "training.max_grad_norm")
        _require_positive_finite(self.num_train_epochs, "training.num_train_epochs")
        if float(self.num_train_epochs) > 10:
            raise TrainingConfigurationError(
                "training.num_train_epochs must not exceed the Milestone 6 ceiling of 10."
            )
        _require_finite(self.warmup_ratio, "training.warmup_ratio")
        if not 0 <= float(self.warmup_ratio) < 1:
            raise TrainingConfigurationError("training.warmup_ratio must be in [0, 1).")

        for name, value in (
            ("fp16", self.fp16),
            ("bf16", self.bf16),
            ("gradient_checkpointing", self.gradient_checkpointing),
            ("full_determinism", self.full_determinism),
        ):
            if not isinstance(value, bool):
                raise TrainingConfigurationError(f"training.{name} must be a boolean.")
        if self.device == "t4" and (not self.fp16 or self.bf16):
            raise TrainingConfigurationError(
                "T4 training requires fp16=true and bf16=false."
            )
        if self.device == "cpu" and (self.fp16 or self.bf16):
            raise TrainingConfigurationError(
                "CPU training requires fp16=false and bf16=false."
            )
        if self.fp16 and self.bf16:
            raise TrainingConfigurationError("fp16 and bf16 cannot both be enabled.")

        if self.lr_scheduler_type != "linear":
            raise TrainingConfigurationError("training.lr_scheduler_type must be 'linear'.")
        if self.evaluation_strategy != "epoch":
            raise TrainingConfigurationError("training.evaluation_strategy must be 'epoch'.")
        if self.save_strategy != "epoch":
            raise TrainingConfigurationError("training.save_strategy must be 'epoch'.")
        if self.logging_strategy not in SUPPORTED_INTERVAL_STRATEGIES:
            raise TrainingConfigurationError(
                "training.logging_strategy must be 'steps' or 'epoch'."
            )
        if self.report_to != "none":
            raise TrainingConfigurationError(
                "training.report_to must be 'none'; external tracking remains optional."
            )

        actual = self.effective_batch_size
        if actual != self.expected_effective_batch_size:
            raise TrainingConfigurationError(
                "training.effective_batch_size does not match "
                "per_device_train_batch_size × world_size × "
                f"gradient_accumulation_steps: expected "
                f"{self.expected_effective_batch_size}, calculated {actual}."
            )

    @property
    def effective_batch_size(self) -> int:
        """Return the validated global effective train batch size."""

        return (
            self.per_device_train_batch_size
            * self.world_size
            * self.gradient_accumulation_steps
        )

    @property
    def use_cpu(self) -> bool:
        """Return whether Trainer must force CPU execution."""

        return self.device == "cpu"

    def to_dict(self) -> dict[str, Any]:
        """Return stable, JSON-compatible resolved settings."""

        values = asdict(self)
        values["output_dir"] = str(self.output_dir)
        values.pop("expected_effective_batch_size")
        values["effective_batch_size"] = self.effective_batch_size
        values["use_cpu"] = self.use_cpu
        return values

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        world_size: int | None = None,
    ) -> TrainingSettings:
        """Build settings from YAML data and an optional runtime world size."""

        if not isinstance(config, Mapping):
            raise TrainingConfigurationError("Configuration root must be a mapping.")
        training = config.get("training")
        if not isinstance(training, Mapping):
            raise TrainingConfigurationError(
                "Configuration section 'training' must be a mapping."
            )
        required_names = (
            "profile",
            "device",
            "output_dir",
            "per_device_train_batch_size",
            "per_device_eval_batch_size",
            "gradient_accumulation_steps",
            "effective_batch_size",
            "world_size",
            "learning_rate",
            "weight_decay",
            "warmup_ratio",
            "num_train_epochs",
            "fp16",
            "bf16",
            "gradient_checkpointing",
            "max_grad_norm",
            "lr_scheduler_type",
            "evaluation_strategy",
            "save_strategy",
            "logging_strategy",
            "logging_steps",
            "seed",
            "full_determinism",
            "dataloader_num_workers",
            "report_to",
        )
        missing = [name for name in required_names if name not in training]
        if missing:
            raise TrainingConfigurationError(
                "Training configuration is missing required values: "
                + ", ".join(sorted(missing))
            )
        if not isinstance(training["output_dir"], str):
            raise TrainingConfigurationError("training.output_dir must be a path string.")

        values = {name: training[name] for name in required_names}
        values["expected_effective_batch_size"] = values.pop("effective_batch_size")
        values["output_dir"] = Path(values["output_dir"])
        if world_size is not None:
            values["world_size"] = world_size
        return cls(**values)


def validate_output_directory(path: str | Path) -> Path:
    """Require a path beneath a generated-output directory ignored by Git."""

    output_dir = Path(path)
    if not output_dir.parts or output_dir == Path(".") or ".." in output_dir.parts:
        raise TrainingConfigurationError("training.output_dir is not a safe output path.")
    parts = output_dir.parts[1:] if output_dir.is_absolute() else output_dir.parts
    if not GENERATED_OUTPUT_ROOTS.intersection(parts):
        allowed = ", ".join(sorted(GENERATED_OUTPUT_ROOTS))
        raise TrainingConfigurationError(
            f"training.output_dir must be under an ignored output root: {allowed}."
        )
    return output_dir


def _require_integer(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TrainingConfigurationError(f"{name} must be an integer.")


def _require_positive_integer(value: object, name: str) -> None:
    _require_integer(value, name)
    if int(value) <= 0:
        raise TrainingConfigurationError(f"{name} must be positive.")


def _require_non_negative_integer(value: object, name: str) -> None:
    _require_integer(value, name)
    if int(value) < 0:
        raise TrainingConfigurationError(f"{name} must be non-negative.")


def _require_finite(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise TrainingConfigurationError(f"{name} must be a finite number.")


def _require_positive_finite(value: object, name: str) -> None:
    _require_finite(value, name)
    if float(value) <= 0:
        raise TrainingConfigurationError(f"{name} must be positive.")


def _require_non_negative_finite(value: object, name: str) -> None:
    _require_finite(value, name)
    if float(value) < 0:
        raise TrainingConfigurationError(f"{name} must be non-negative.")
