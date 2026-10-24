"""Dynamic multimodal collation for LayoutLMv3 token classification."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from invoice_ai.modeling import IGNORE_INDEX

PAD_BOX = [0, 0, 0, 0]
REQUIRED_FEATURES = frozenset(
    {"attention_mask", "bbox", "input_ids", "labels", "pixel_values"}
)


class CollationError(ValueError):
    """Raised when model windows cannot form a valid LayoutLMv3 batch."""


@dataclass(frozen=True, slots=True)
class LayoutLMv3DataCollator:
    """Pad text/layout fields together and stack fixed-size image tensors."""

    tokenizer: Any
    label_pad_token_id: int = IGNORE_INDEX
    pad_to_multiple_of: int | None = None

    def __post_init__(self) -> None:
        if not callable(getattr(self.tokenizer, "pad", None)):
            raise CollationError("tokenizer must expose a callable pad method.")
        if getattr(self.tokenizer, "padding_side", None) not in {"left", "right"}:
            raise CollationError("tokenizer.padding_side must be 'left' or 'right'.")
        if isinstance(self.label_pad_token_id, bool) or not isinstance(
            self.label_pad_token_id, int
        ):
            raise CollationError("label_pad_token_id must be an integer.")
        if self.pad_to_multiple_of is not None and (
            isinstance(self.pad_to_multiple_of, bool)
            or not isinstance(self.pad_to_multiple_of, int)
            or self.pad_to_multiple_of <= 0
        ):
            raise CollationError("pad_to_multiple_of must be a positive integer or None.")

    def __call__(self, features: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Return a PyTorch batch accepted by LayoutLMv3ForTokenClassification."""

        values = collate_layoutlmv3_features(
            self.tokenizer,
            features,
            label_pad_token_id=self.label_pad_token_id,
            pad_to_multiple_of=self.pad_to_multiple_of,
        )
        try:
            import torch
        except ImportError as error:
            raise CollationError(
                "PyTorch is required for training; install the modeling extra."
            ) from error

        pixel_values = values.pop("pixel_values")
        try:
            batch = {
                name: torch.tensor(value, dtype=torch.long)
                for name, value in values.items()
            }
            batch["pixel_values"] = torch.stack(
                [torch.as_tensor(value) for value in pixel_values]
            )
        except (RuntimeError, TypeError, ValueError) as error:
            raise CollationError(
                "Model features could not be converted into a rectangular PyTorch batch."
            ) from error
        return batch


def collate_layoutlmv3_features(
    tokenizer: Any,
    features: Sequence[Mapping[str, Any]],
    *,
    label_pad_token_id: int = IGNORE_INDEX,
    pad_to_multiple_of: int | None = None,
) -> dict[str, Any]:
    """Build a rectangular Python batch while keeping bbox and labels aligned."""

    if not features:
        raise CollationError("features must contain at least one model window.")
    padding_side = getattr(tokenizer, "padding_side", None)
    if not callable(getattr(tokenizer, "pad", None)) or padding_side not in {
        "left",
        "right",
    }:
        raise CollationError("tokenizer must support left or right padding.")

    text_features: list[dict[str, Any]] = []
    boxes: list[list[list[int]]] = []
    labels: list[list[int]] = []
    pixel_values: list[Any] = []
    token_type_presence: set[bool] = set()
    for feature in features:
        if not isinstance(feature, Mapping):
            raise CollationError("Every feature must be a mapping.")
        missing = sorted(REQUIRED_FEATURES.difference(feature))
        if missing:
            raise CollationError(
                "Model feature is missing required fields: " + ", ".join(missing) + "."
            )
        input_ids = _integer_list(feature["input_ids"], "input_ids")
        attention_mask = _integer_list(feature["attention_mask"], "attention_mask")
        feature_boxes = _boxes(feature["bbox"])
        feature_labels = _integer_list(feature["labels"], "labels")
        if len(
            {len(input_ids), len(attention_mask), len(feature_boxes), len(feature_labels)}
        ) != 1 or not input_ids:
            raise CollationError(
                "input_ids, attention_mask, bbox, and labels must have one equal, "
                "non-zero sequence length."
            )

        token_feature: dict[str, Any] = {
            "attention_mask": attention_mask,
            "input_ids": input_ids,
        }
        has_token_type_ids = "token_type_ids" in feature
        token_type_presence.add(has_token_type_ids)
        if has_token_type_ids:
            token_type_ids = _integer_list(feature["token_type_ids"], "token_type_ids")
            if len(token_type_ids) != len(input_ids):
                raise CollationError("token_type_ids must align with input_ids.")
            token_feature["token_type_ids"] = token_type_ids
        text_features.append(token_feature)
        boxes.append(feature_boxes)
        labels.append(feature_labels)
        pixel_values.append(feature["pixel_values"])

    if len(token_type_presence) != 1:
        raise CollationError("token_type_ids must be present in every feature or none of them.")

    padded = tokenizer.pad(
        text_features,
        padding="longest",
        pad_to_multiple_of=pad_to_multiple_of,
        return_tensors=None,
    )
    if not isinstance(padded, Mapping):
        raise CollationError("tokenizer.pad must return a mapping.")
    padded_batch = {
        name: _nested_integer_lists(value, name) for name, value in padded.items()
    }
    padded_input_ids = padded_batch.get("input_ids")
    if padded_input_ids is None or len(padded_input_ids) != len(features):
        raise CollationError("tokenizer.pad returned an invalid input_ids batch.")
    sequence_lengths = {len(values) for values in padded_input_ids}
    if len(sequence_lengths) != 1:
        raise CollationError("tokenizer.pad did not return rectangular input_ids.")
    target_length = sequence_lengths.pop()
    for name, values in padded_batch.items():
        if len(values) != len(features) or any(
            len(sequence) != target_length for sequence in values
        ):
            raise CollationError(f"tokenizer.pad returned a misaligned {name} batch.")

    padded_batch["bbox"] = [
        _pad_sequence(value, target_length, PAD_BOX, padding_side) for value in boxes
    ]
    padded_batch["labels"] = [
        _pad_sequence(value, target_length, label_pad_token_id, padding_side)
        for value in labels
    ]
    padded_batch["pixel_values"] = pixel_values
    return padded_batch


def _pad_sequence(
    values: list[Any],
    target_length: int,
    pad_value: Any,
    padding_side: str,
) -> list[Any]:
    padding_length = target_length - len(values)
    if padding_length < 0:
        raise CollationError("tokenizer.pad shortened an input sequence.")
    padding = [pad_value for _ in range(padding_length)]
    return values + padding if padding_side == "right" else padding + values


def _integer_list(value: Any, name: str) -> list[int]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise CollationError(f"{name} must be an integer sequence.")
    if any(isinstance(item, bool) or not isinstance(item, int) for item in value):
        raise CollationError(f"{name} must contain only integers.")
    return list(value)


def _nested_integer_lists(value: Any, name: str) -> list[list[int]]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise CollationError(f"Padded {name} must be a sequence of sequences.")
    return [_integer_list(sequence, name) for sequence in value]


def _boxes(value: Any) -> list[list[int]]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise CollationError("bbox must be a sequence of boxes.")
    result: list[list[int]] = []
    for box in value:
        coordinates = _integer_list(box, "bbox")
        if len(coordinates) != 4:
            raise CollationError("Every bounding box must contain four integers.")
        result.append(coordinates)
    return result
