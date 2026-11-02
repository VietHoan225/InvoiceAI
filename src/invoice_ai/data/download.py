"""Reproducible acquisition of a pinned Hugging Face SROIE dataset revision."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from typing import Any

from invoice_ai import __version__
from invoice_ai.config import ConfigError
from invoice_ai.data.exclusions import RecordExclusion, apply_exclusions
from invoice_ai.data.schema import (
    REQUIRED_RECORD_FIELDS,
    REQUIRED_SPLITS,
    DatasetInventory,
    inventory_dataset,
)

FULL_COMMIT_PATTERN = re.compile(r"^[0-9a-fA-F]{40}$")
MOVING_REVISIONS = frozenset({"main", "master", "develop", "dev", "latest", "head"})

DatasetLoader = Callable[[str, str, Path], Mapping[str, Any]]


class AcquisitionError(RuntimeError):
    """Raised when dataset acquisition cannot complete."""


class ImmutableRevisionError(ValueError):
    """Raised when a dataset revision is absent or potentially mutable."""


@dataclass(frozen=True, slots=True)
class DatasetSource:
    """Validated source and local destination for one immutable dataset revision."""

    repository: str
    revision: str
    raw_root: Path
    manifest_filename: str = "manifest.json"

    def __post_init__(self) -> None:
        if not isinstance(self.repository, str) or not self.repository.strip():
            raise ConfigError("data.dataset_id must be a non-empty string.")
        normalized_revision = validate_immutable_revision(self.revision)
        object.__setattr__(self, "revision", normalized_revision)
        object.__setattr__(self, "raw_root", Path(self.raw_root))
        manifest_path = Path(self.manifest_filename)
        if manifest_path.is_absolute() or manifest_path.name != self.manifest_filename:
            raise ConfigError("data.manifest_filename must be a plain filename.")

    @property
    def revision_root(self) -> Path:
        """Return the ignored local directory dedicated to this revision."""

        return self.raw_root / self.revision

    @property
    def cache_dir(self) -> Path:
        """Return the Hugging Face cache directory for this revision."""

        return self.revision_root / "cache"

    @property
    def manifest_path(self) -> Path:
        """Return the generated provenance manifest path."""

        return self.revision_root / self.manifest_filename

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> DatasetSource:
        """Build and validate a source from a loaded project configuration."""

        data = config.get("data")
        if not isinstance(data, Mapping):
            raise ConfigError("Configuration section 'data' must be a mapping.")

        repository = data.get("dataset_id")
        revision = data.get("dataset_revision")
        raw_root = data.get("raw_root")
        manifest_filename = data.get("manifest_filename", "manifest.json")
        if not isinstance(repository, str):
            raise ConfigError("data.dataset_id must be a string.")
        if not isinstance(revision, str):
            raise ImmutableRevisionError(
                "data.dataset_revision must be an immutable 40-character commit SHA."
            )
        if not isinstance(raw_root, str) or not raw_root.strip():
            raise ConfigError("data.raw_root must be a non-empty path string.")
        if not isinstance(manifest_filename, str) or not manifest_filename.strip():
            raise ConfigError("data.manifest_filename must be a non-empty string.")

        return cls(
            repository=repository,
            revision=revision,
            raw_root=Path(raw_root),
            manifest_filename=manifest_filename,
        )


@dataclass(frozen=True, slots=True)
class AcquisitionResult:
    """Result of a successful acquisition and validation operation."""

    manifest_path: Path
    manifest: dict[str, Any]


def validate_immutable_revision(revision: str) -> str:
    """Require a full Git commit SHA and reject moving revision names."""

    if not isinstance(revision, str):
        raise ImmutableRevisionError(
            "Dataset revision must be a full 40-character hexadecimal commit SHA."
        )
    normalized = revision.strip()
    if normalized.lower() in MOVING_REVISIONS or not FULL_COMMIT_PATTERN.fullmatch(normalized):
        raise ImmutableRevisionError(
            "Dataset revision must be a full 40-character hexadecimal commit SHA; "
            f"moving or abbreviated revision '{revision}' is not allowed."
        )
    return normalized.lower()


def load_huggingface_dataset(
    repository: str,
    revision: str,
    cache_dir: Path,
) -> Mapping[str, Any]:
    """Load a pinned dataset revision through Hugging Face Datasets."""

    try:
        from datasets import load_dataset
    except ImportError as error:
        raise AcquisitionError(
            "Hugging Face Datasets is required for acquisition. Install project dependencies."
        ) from error

    loaded = load_dataset(repository, revision=revision, cache_dir=str(cache_dir))
    if not isinstance(loaded, Mapping):
        raise AcquisitionError("Hugging Face loader did not return a mapping of splits.")
    return loaded


def acquire_dataset(
    source: DatasetSource,
    *,
    loader: DatasetLoader = load_huggingface_dataset,
    acquired_at: datetime | None = None,
    exclusions: Sequence[RecordExclusion] = (),
) -> AcquisitionResult:
    """Acquire, validate, inventory, and record one pinned dataset revision."""

    validate_immutable_revision(source.revision)
    source.cache_dir.mkdir(parents=True, exist_ok=True)
    try:
        dataset = loader(source.repository, source.revision, source.cache_dir)
    except AcquisitionError:
        raise
    except Exception as error:
        raise AcquisitionError(
            f"Failed to acquire '{source.repository}' at revision '{source.revision}'."
        ) from error

    dataset = apply_exclusions(dataset, exclusions)
    inventory = inventory_dataset(dataset)
    timestamp = acquired_at or datetime.now(timezone.utc)
    manifest = build_manifest(
        source,
        inventory,
        acquired_at=timestamp,
        exclusions=exclusions,
    )
    write_manifest(source.manifest_path, manifest)
    return AcquisitionResult(manifest_path=source.manifest_path, manifest=manifest)


def build_acquisition_plan(source: DatasetSource) -> dict[str, str]:
    """Return a filesystem-free acquisition plan for CLI dry-runs."""

    return {
        "dataset_repository": source.repository,
        "dataset_revision": source.revision,
        "cache_directory": str(source.cache_dir),
        "manifest_path": str(source.manifest_path),
    }


def build_manifest(
    source: DatasetSource,
    inventory: DatasetInventory,
    *,
    acquired_at: datetime,
    exclusions: Sequence[RecordExclusion] = (),
) -> dict[str, Any]:
    """Build a deterministic manifest except for the explicit timestamp field."""

    stable_content: dict[str, Any] = {
        "manifest_version": 1,
        "dataset": {
            "repository": source.repository,
            "revision": source.revision,
        },
        "inventory": inventory.to_dict(),
        "validation": {
            "status": "passed",
            "excluded_records": [item.to_dict() for item in exclusions],
            "required_splits": sorted(REQUIRED_SPLITS),
            "required_record_fields": sorted(REQUIRED_RECORD_FIELDS),
        },
        "tool": {
            "name": "invoice-ai",
            "version": __version__,
        },
    }
    digest = sha256(_canonical_json(stable_content).encode("utf-8")).hexdigest()
    return {
        **stable_content,
        "acquisition": {"timestamp_utc": _format_timestamp(acquired_at)},
        "integrity": {"inventory_sha256": digest},
    }


def write_manifest(path: Path, manifest: Mapping[str, Any]) -> None:
    """Write a manifest atomically with stable formatting."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(f"{path.suffix}.tmp")
    temporary_path.write_text(_canonical_json(manifest), encoding="utf-8")
    temporary_path.replace(path)


def _canonical_json(value: Mapping[str, Any]) -> str:
    return json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def _format_timestamp(value: datetime) -> str:
    if value.tzinfo is None:
        raise ValueError("Acquisition timestamp must be timezone-aware.")
    utc_value = value.astimezone(timezone.utc).replace(microsecond=0)
    return utc_value.isoformat().replace("+00:00", "Z")
