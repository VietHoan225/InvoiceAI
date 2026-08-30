"""Schema validation and inventory generation for raw SROIE records."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral
from typing import Any

REQUIRED_SPLITS = frozenset({"train", "test"})
REQUIRED_RECORD_FIELDS = frozenset(
    {"image", "key", "image_size", "entities", "words", "bboxes"}
)
REQUIRED_ENTITY_FIELDS = frozenset({"company", "address", "date", "total"})


class SchemaValidationError(ValueError):
    """Raised when loaded dataset content does not match the SROIE contract."""


@dataclass(frozen=True, slots=True)
class SplitInventory:
    """Validated inventory for one loaded dataset split."""

    example_count: int
    observed_schema: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""

        return {
            "example_count": self.example_count,
            "observed_schema": self.observed_schema,
        }


@dataclass(frozen=True, slots=True)
class DatasetInventory:
    """Validated inventory for every loaded split."""

    splits: dict[str, SplitInventory]

    @property
    def total_examples(self) -> int:
        """Return the actual number of examples across all loaded splits."""

        return sum(split.example_count for split in self.splits.values())

    def to_dict(self) -> dict[str, Any]:
        """Return a stable JSON-serializable representation."""

        return {
            "split_count": len(self.splits),
            "total_examples": self.total_examples,
            "splits": {
                name: self.splits[name].to_dict() for name in sorted(self.splits)
            },
        }


def validate_sroie_record(record: Any, *, split: str, index: int) -> None:
    """Validate one raw record against the expected SROIE acquisition schema."""

    context = f"split '{split}' record {index}"
    if not isinstance(record, Mapping):
        raise SchemaValidationError(f"{context}: record must be a mapping.")

    missing = REQUIRED_RECORD_FIELDS.difference(record)
    if missing:
        names = ", ".join(sorted(missing))
        raise SchemaValidationError(f"{context}: missing required fields: {names}")

    key = record["key"]
    if not isinstance(key, str) or not key.strip():
        raise SchemaValidationError(f"{context}: 'key' must be a non-empty string.")

    if record["image"] is None:
        raise SchemaValidationError(f"{context}: 'image' must not be null.")

    _validate_image_size(record["image_size"], context)
    _validate_entities(record["entities"], context)
    words = _validate_words(record["words"], context)
    boxes = _validate_boxes(record["bboxes"], context)
    if len(words) != len(boxes):
        raise SchemaValidationError(
            f"{context}: 'words' and 'bboxes' must have equal lengths "
            f"({len(words)} != {len(boxes)})."
        )


def inventory_dataset(dataset: Any) -> DatasetInventory:
    """Validate all loaded splits and return counts and observed schemas."""

    if not isinstance(dataset, Mapping):
        raise SchemaValidationError("Loaded dataset must be a mapping of split names to splits.")

    missing_splits = REQUIRED_SPLITS.difference(dataset)
    if missing_splits:
        names = ", ".join(sorted(missing_splits))
        raise SchemaValidationError(f"Dataset is missing required splits: {names}")

    inventories: dict[str, SplitInventory] = {}
    seen_keys: set[str] = set()
    for split_name in sorted(dataset):
        split = dataset[split_name]
        try:
            expected_count = len(split)
        except TypeError as error:
            raise SchemaValidationError(
                f"Split '{split_name}' must provide a finite length."
            ) from error

        if expected_count == 0:
            raise SchemaValidationError(f"Split '{split_name}' must not be empty.")

        first_record: Mapping[str, Any] | None = None
        actual_count = 0
        for index, record in enumerate(split):
            validate_sroie_record(record, split=split_name, index=index)
            if first_record is None:
                first_record = record
            key = record["key"]
            if key in seen_keys:
                raise SchemaValidationError(
                    f"split '{split_name}' record {index}: duplicate key '{key}'."
                )
            seen_keys.add(key)
            actual_count += 1

        if actual_count != expected_count:
            raise SchemaValidationError(
                f"Split '{split_name}' reported {expected_count} examples but yielded "
                f"{actual_count}."
            )

        inventories[split_name] = SplitInventory(
            example_count=actual_count,
            observed_schema=_observe_schema(split, first_record),
        )

    return DatasetInventory(splits=inventories)


def _validate_image_size(value: Any, context: str) -> None:
    if not isinstance(value, Mapping):
        raise SchemaValidationError(f"{context}: 'image_size' must be a mapping.")
    for dimension in ("width", "height"):
        size = value.get(dimension)
        if isinstance(size, bool) or not isinstance(size, Integral) or size <= 0:
            raise SchemaValidationError(
                f"{context}: image_size.{dimension} must be a positive integer."
            )


def _validate_entities(value: Any, context: str) -> None:
    if not isinstance(value, Mapping):
        raise SchemaValidationError(f"{context}: 'entities' must be a mapping.")
    missing = REQUIRED_ENTITY_FIELDS.difference(value)
    if missing:
        names = ", ".join(sorted(missing))
        raise SchemaValidationError(f"{context}: missing entity fields: {names}")
    for field in sorted(REQUIRED_ENTITY_FIELDS):
        entity = value[field]
        if not isinstance(entity, str) or not entity.strip():
            raise SchemaValidationError(
                f"{context}: entity '{field}' must be a non-empty string."
            )


def _validate_words(value: Any, context: str) -> Sequence[Any]:
    if not _is_sequence(value) or not value:
        raise SchemaValidationError(f"{context}: 'words' must be a non-empty sequence.")
    for word_index, word in enumerate(value):
        if not isinstance(word, str) or not word.strip():
            raise SchemaValidationError(
                f"{context}: words[{word_index}] must be a non-empty string."
            )
    return value


def _validate_boxes(value: Any, context: str) -> Sequence[Any]:
    if not _is_sequence(value) or not value:
        raise SchemaValidationError(f"{context}: 'bboxes' must be a non-empty sequence.")
    for box_index, box in enumerate(value):
        if not _is_sequence(box) or len(box) != 4:
            raise SchemaValidationError(
                f"{context}: bboxes[{box_index}] must contain four coordinates."
            )
        if any(
            isinstance(coordinate, bool) or not isinstance(coordinate, Integral)
            for coordinate in box
        ):
            raise SchemaValidationError(
                f"{context}: bboxes[{box_index}] coordinates must be integers."
            )
        x0, y0, x1, y1 = box
        if min(box) < 0 or x0 > x1 or y0 > y1:
            raise SchemaValidationError(
                f"{context}: bboxes[{box_index}] has invalid coordinate ordering."
            )
    return value


def _is_sequence(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray))


def _observe_schema(split: Any, first_record: Mapping[str, Any] | None) -> dict[str, Any]:
    features = getattr(split, "features", None)
    if features is not None:
        if callable(getattr(features, "to_dict", None)):
            features = features.to_dict()
        return _json_safe(features)
    if first_record is None:
        return {}
    return {name: _describe_value(first_record[name]) for name in sorted(first_record)}


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(value[key]) for key in sorted(value, key=str)}
    if _is_sequence(value):
        return [_json_safe(item) for item in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return f"{type(value).__module__}.{type(value).__qualname__}"


def _describe_value(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return {
            "type": "mapping",
            "fields": {name: _describe_value(value[name]) for name in sorted(value)},
        }
    if _is_sequence(value):
        return {
            "type": "sequence",
            "item": _describe_value(value[0]) if value else {"type": "unknown"},
        }
    if value is None:
        return {"type": "null"}
    if isinstance(value, bool):
        return {"type": "boolean"}
    if isinstance(value, Integral):
        return {"type": "integer"}
    if isinstance(value, float):
        return {"type": "number"}
    if isinstance(value, str):
        return {"type": "string"}
    return {"type": f"{type(value).__module__}.{type(value).__qualname__}"}
