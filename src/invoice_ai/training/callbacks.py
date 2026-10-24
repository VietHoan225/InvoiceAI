"""Trainer callback for reproducibility files in every checkpoint."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from transformers import TrainerCallback
from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR

RUN_METADATA_FILENAME = "run_metadata.json"
RESOLVED_CONFIG_FILENAME = "resolved_config.json"


class ProvenanceCallback(TrainerCallback):
    """Attach resolved configuration and run provenance to saved checkpoints."""

    def __init__(
        self,
        metadata: Mapping[str, Any],
        resolved_config: Mapping[str, Any],
    ) -> None:
        self._metadata = _json_mapping(metadata, "metadata")
        self._resolved_config = _json_mapping(resolved_config, "resolved_config")

    def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        """Write provenance after Trainer creates a checkpoint directory."""

        checkpoint_dir = (
            Path(args.output_dir)
            / f"{PREFIX_CHECKPOINT_DIR}-{int(state.global_step)}"
        )
        write_run_files(checkpoint_dir, self._metadata, self._resolved_config)


def write_run_files(
    output_dir: Path,
    metadata: Mapping[str, Any],
    resolved_config: Mapping[str, Any],
) -> None:
    """Atomically write stable JSON provenance files beneath an ignored output path."""

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(
        output_dir / RUN_METADATA_FILENAME,
        _json_mapping(metadata, "metadata"),
    )
    _write_json_atomic(
        output_dir / RESOLVED_CONFIG_FILENAME,
        _json_mapping(resolved_config, "resolved_config"),
    )


def _json_mapping(value: Mapping[str, Any], name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping.")
    try:
        encoded = json.dumps(value, sort_keys=True)
        decoded = json.loads(encoded)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must contain only JSON-compatible values.") from error
    if not isinstance(decoded, dict):
        raise TypeError(f"{name} must resolve to a JSON object.")
    return decoded


def _write_json_atomic(path: Path, value: Mapping[str, Any]) -> None:
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(path)
