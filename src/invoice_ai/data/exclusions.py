"""Explicit, audited exclusion of known-invalid records from the source dataset."""

from __future__ import annotations

import logging
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from invoice_ai.config import ConfigError
from invoice_ai.data.schema import SchemaValidationError, validate_sroie_record

LOGGER = logging.getLogger(__name__)

EXCLUDABLE_SPLITS = frozenset({"train"})


class RecordExclusionError(ValueError):
    """Raised when a configured exclusion is unsafe, stale, or unnecessary."""


@dataclass(frozen=True, slots=True)
class RecordExclusion:
    """One source record that is removed from a split, with the reason on record."""

    split: str
    key: str
    reason: str

    def __post_init__(self) -> None:
        if self.split not in EXCLUDABLE_SPLITS:
            raise ConfigError(
                f"data.excluded_records split '{self.split}' is not allowed; "
                f"only {sorted(EXCLUDABLE_SPLITS)} may be excluded so the held-out "
                "test split stays intact."
            )
        for name, value in (("key", self.key), ("reason", self.reason)):
            if not isinstance(value, str) or not value.strip():
                raise ConfigError(f"data.excluded_records {name} must be a non-empty string.")

    def to_dict(self) -> dict[str, str]:
        """Return a JSON-serializable representation."""

        return {"key": self.key, "reason": self.reason, "split": self.split}


class _FilteredSplit:
    """Lazy view of a split that skips the given record indices."""

    def __init__(self, split: Any, kept_indices: Sequence[int]) -> None:
        self._split = split
        self._kept_indices = tuple(kept_indices)
        self.features = getattr(split, "features", None)

    def __len__(self) -> int:
        return len(self._kept_indices)

    def __iter__(self) -> Iterator[Any]:
        for index in self._kept_indices:
            yield self._split[index]


def parse_record_exclusions(config: Mapping[str, Any]) -> tuple[RecordExclusion, ...]:
    """Read ``data.excluded_records`` from the project configuration."""

    data = config.get("data")
    if not isinstance(data, Mapping):
        raise ConfigError("Configuration section 'data' must be a mapping.")
    entries = data.get("excluded_records", [])
    if not isinstance(entries, Sequence) or isinstance(entries, (str, bytes)):
        raise ConfigError("data.excluded_records must be a list.")

    exclusions: list[RecordExclusion] = []
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise ConfigError("Each data.excluded_records entry must be a mapping.")
        unknown = set(entry) - {"split", "key", "reason"}
        if unknown:
            raise ConfigError(
                "Unknown data.excluded_records fields: " + ", ".join(sorted(unknown))
            )
        exclusions.append(
            RecordExclusion(
                split=entry.get("split"),  # type: ignore[arg-type]
                key=entry.get("key"),  # type: ignore[arg-type]
                reason=entry.get("reason"),  # type: ignore[arg-type]
            )
        )
    identities = [(item.split, item.key) for item in exclusions]
    if len(set(identities)) != len(identities):
        raise ConfigError("data.excluded_records contains duplicate entries.")
    return tuple(sorted(exclusions, key=lambda item: (item.split, item.key)))


def apply_exclusions(
    dataset: Mapping[str, Any],
    exclusions: Sequence[RecordExclusion],
) -> Mapping[str, Any]:
    """Return the dataset without the excluded records.

    Every exclusion must name a record that exists and that genuinely fails schema
    validation, so the list can neither go stale nor silently drop valid data.
    """

    if not exclusions:
        return dataset
    if not isinstance(dataset, Mapping):
        raise RecordExclusionError("Dataset must be a mapping of split names to splits.")

    filtered: dict[str, Any] = dict(dataset)
    for split_name in sorted({item.split for item in exclusions}):
        if split_name not in dataset:
            raise RecordExclusionError(f"Cannot exclude from missing split '{split_name}'.")
        split = dataset[split_name]
        index_by_key = _index_by_key(split)
        dropped: set[int] = set()
        for item in (item for item in exclusions if item.split == split_name):
            index = index_by_key.get(item.key)
            if index is None:
                raise RecordExclusionError(
                    f"Excluded record '{item.key}' was not found in split '{split_name}'."
                )
            try:
                validate_sroie_record(split[index], split=split_name, index=index)
            except SchemaValidationError:
                dropped.add(index)
                LOGGER.warning(
                    "Excluding invalid record '%s' from split '%s': %s",
                    item.key,
                    split_name,
                    item.reason,
                )
            else:
                raise RecordExclusionError(
                    f"Excluded record '{item.key}' in split '{split_name}' is valid; "
                    "remove it from data.excluded_records."
                )
        kept = [index for index in range(len(split)) if index not in dropped]
        filtered[split_name] = _FilteredSplit(split, kept)
    return filtered


def _index_by_key(split: Any) -> dict[str, int]:
    if hasattr(split, "column_names"):
        keys = list(split["key"])
    else:
        keys = [record.get("key") if isinstance(record, Mapping) else None for record in split]
    return {key: index for index, key in enumerate(keys) if isinstance(key, str)}
