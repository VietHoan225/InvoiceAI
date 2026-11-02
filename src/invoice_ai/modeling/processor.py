"""LayoutLMv3 processing for deterministic, word-labeled SROIE records."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral
from typing import Any

from PIL import Image
from transformers import LayoutLMv3Processor

from invoice_ai.config import ConfigError
from invoice_ai.data.dataset import ProcessedRecord
from invoice_ai.data.download import ImmutableRevisionError, validate_immutable_revision
from invoice_ai.modeling.labels import LABEL2ID, LABELS

APPROVED_MODEL_ID = "microsoft/layoutlmv3-base"
IGNORE_INDEX = -100
LAYOUTLM_BOX_MAX = 1000
SUPPORTED_FORMULATION = "token_classification"
SUPPORTED_PADDING = frozenset({"longest", "max_length"})


class ProcessorConfigurationError(ConfigError):
    """Raised when the LayoutLMv3 processing configuration is unsupported."""


class ProcessorEncodingError(ValueError):
    """Raised when a processed record cannot be encoded without losing provenance."""


@dataclass(frozen=True, slots=True)
class LayoutLMv3Settings:
    """Validated Milestone 5 model and processor settings."""

    model_id: str
    model_revision: str
    formulation: str
    apply_ocr: bool
    max_length: int
    overflow_enabled: bool
    stride: int
    padding: bool | str = False

    def __post_init__(self) -> None:
        if self.model_id != APPROVED_MODEL_ID:
            raise ProcessorConfigurationError(
                f"model.model_id must be '{APPROVED_MODEL_ID}'."
            )
        try:
            model_revision = validate_immutable_revision(self.model_revision)
        except ImmutableRevisionError as error:
            raise ProcessorConfigurationError(
                "model.model_revision must be an immutable commit hash with 40 characters."
            ) from error
        object.__setattr__(self, "model_revision", model_revision)
        if self.formulation != SUPPORTED_FORMULATION:
            raise ProcessorConfigurationError(
                f"model.formulation must be '{SUPPORTED_FORMULATION}'."
            )
        if self.apply_ocr is not False:
            raise ProcessorConfigurationError(
                "model.apply_ocr must be false so SROIE-provided OCR remains authoritative."
            )
        if (
            isinstance(self.max_length, bool)
            or not isinstance(self.max_length, Integral)
            or self.max_length != 512
        ):
            raise ProcessorConfigurationError("model.max_length must be 512.")
        if self.overflow_enabled is not True:
            raise ProcessorConfigurationError("model.overflow.enabled must be true.")
        if (
            isinstance(self.stride, bool)
            or not isinstance(self.stride, int)
            or self.stride < 0
            or self.stride >= self.max_length
        ):
            raise ProcessorConfigurationError(
                "model.overflow.stride must be an integer in [0, max_length)."
            )
        _validate_padding(self.padding)

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> LayoutLMv3Settings:
        """Build validated settings from the project configuration."""

        if not isinstance(config, Mapping):
            raise ProcessorConfigurationError("Configuration root must be a mapping.")
        model = config.get("model")
        if not isinstance(model, Mapping):
            raise ProcessorConfigurationError("Configuration section 'model' must be a mapping.")
        overflow = model.get("overflow")
        if not isinstance(overflow, Mapping):
            raise ProcessorConfigurationError("model.overflow must be a mapping.")
        labels = model.get("labels")
        if not _is_sequence(labels) or tuple(labels) != LABELS:
            raise ProcessorConfigurationError(
                "model.labels must exactly match the approved nine-label BIO vocabulary."
            )

        required = {
            "model_id": model.get("model_id"),
            "model_revision": model.get("model_revision"),
            "formulation": model.get("formulation"),
            "apply_ocr": model.get("apply_ocr"),
            "max_length": model.get("max_length"),
            "overflow_enabled": overflow.get("enabled"),
            "stride": overflow.get("stride"),
            "padding": model.get("padding"),
        }
        missing = [name for name, value in required.items() if value is None]
        if missing:
            raise ProcessorConfigurationError(
                "Model configuration is missing required values: "
                + ", ".join(sorted(missing))
            )
        for name in ("model_id", "model_revision", "formulation"):
            if not isinstance(required[name], str):
                raise ProcessorConfigurationError(f"model.{name} must be a string.")

        return cls(**required)


@dataclass(frozen=True, slots=True)
class WindowMetadata:
    """Deterministic provenance for one overflow window."""

    document_id: str
    window_index: int
    overflow_to_sample_mapping: int
    source_word_indices: tuple[int | None, ...]
    covered_source_word_indices: tuple[int, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "covered_source_word_indices": list(self.covered_source_word_indices),
            "document_id": self.document_id,
            "overflow_to_sample_mapping": self.overflow_to_sample_mapping,
            "source_word_indices": list(self.source_word_indices),
            "window_index": self.window_index,
        }


@dataclass(frozen=True, slots=True)
class ModelInputWindow:
    """One unbatched LayoutLMv3 token-classification example."""

    input_ids: tuple[int, ...]
    attention_mask: tuple[int, ...]
    bbox: tuple[tuple[int, int, int, int], ...]
    pixel_values: Any
    labels: tuple[int, ...]
    metadata: WindowMetadata
    token_type_ids: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        sequence_length = len(self.input_ids)
        if sequence_length == 0:
            raise ProcessorEncodingError("Encoded windows must not be empty.")
        aligned_lengths = {
            "attention_mask": len(self.attention_mask),
            "bbox": len(self.bbox),
            "labels": len(self.labels),
            "source_word_indices": len(self.metadata.source_word_indices),
        }
        if self.token_type_ids is not None:
            aligned_lengths["token_type_ids"] = len(self.token_type_ids)
        mismatched = {
            name: length for name, length in aligned_lengths.items() if length != sequence_length
        }
        if mismatched:
            raise ProcessorEncodingError(
                f"Encoded window fields must have length {sequence_length}; got {mismatched}."
            )

    def model_inputs(self) -> dict[str, Any]:
        """Return only arguments accepted by LayoutLMv3ForTokenClassification."""

        inputs: dict[str, Any] = {
            "attention_mask": list(self.attention_mask),
            "bbox": [list(box) for box in self.bbox],
            "input_ids": list(self.input_ids),
            "labels": list(self.labels),
            "pixel_values": self.pixel_values,
        }
        if self.token_type_ids is not None:
            inputs["token_type_ids"] = list(self.token_type_ids)
        return inputs

    def to_dict(self) -> dict[str, Any]:
        """Return model inputs plus non-model overflow metadata."""

        return {**self.model_inputs(), "metadata": self.metadata.to_dict()}


def normalize_layoutlm_box(
    box: Sequence[int],
    *,
    image_width: int,
    image_height: int,
) -> tuple[int, int, int, int]:
    """Scale a source-image box into LayoutLMv3's clamped integer range."""

    _validate_image_dimensions(image_width, image_height)
    if not _is_sequence(box):
        raise ProcessorEncodingError("Bounding box must be a sequence of four integers.")
    if len(box) != 4:
        raise ProcessorEncodingError("Bounding box must contain four coordinates.")
    if any(
        isinstance(coordinate, bool) or not isinstance(coordinate, Integral)
        for coordinate in box
    ):
        raise ProcessorEncodingError("Bounding box coordinates must be integers.")
    x0, y0, x1, y1 = (int(coordinate) for coordinate in box)
    if x0 > x1 or y0 > y1:
        raise ProcessorEncodingError(
            "Bounding box must use ordered coordinates [x0, y0, x1, y1]."
        )

    clamped = (
        min(max(x0, 0), image_width),
        min(max(y0, 0), image_height),
        min(max(x1, 0), image_width),
        min(max(y1, 0), image_height),
    )
    scaled = (
        clamped[0] * LAYOUTLM_BOX_MAX // image_width,
        clamped[1] * LAYOUTLM_BOX_MAX // image_height,
        clamped[2] * LAYOUTLM_BOX_MAX // image_width,
        clamped[3] * LAYOUTLM_BOX_MAX // image_height,
    )
    return tuple(min(max(value, 0), LAYOUTLM_BOX_MAX) for value in scaled)


def load_layoutlmv3_processor(
    settings: LayoutLMv3Settings,
    *,
    local_files_only: bool = False,
) -> LayoutLMv3Processor:
    """Load the pinned LayoutLMv3 processor without enabling internal OCR."""

    if not isinstance(settings, LayoutLMv3Settings):
        raise ProcessorConfigurationError("settings must be LayoutLMv3Settings.")
    processor = LayoutLMv3Processor.from_pretrained(
        settings.model_id,
        revision=settings.model_revision,
        apply_ocr=False,
        local_files_only=local_files_only,
    )
    image_processor = getattr(processor, "image_processor", None)
    if image_processor is None or getattr(image_processor, "apply_ocr", None) is not False:
        raise ProcessorConfigurationError("Loaded processor unexpectedly enabled OCR.")
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is None or not getattr(tokenizer, "is_fast", False):
        raise ProcessorConfigurationError(
            "LayoutLMv3 processing requires a fast tokenizer for deterministic word IDs."
        )
    return processor


def encode_processed_record(
    processor: Any,
    record: ProcessedRecord,
    image: Image.Image,
    settings: LayoutLMv3Settings,
    *,
    padding: bool | str | None = None,
) -> tuple[ModelInputWindow, ...]:
    """Convert one processed record into deterministic overflow windows."""

    if not isinstance(record, ProcessedRecord):
        raise ProcessorEncodingError("record must be a ProcessedRecord.")
    if not isinstance(image, Image.Image):
        raise ProcessorEncodingError("image must be a PIL.Image.Image.")
    if not isinstance(settings, LayoutLMv3Settings):
        raise ProcessorConfigurationError("settings must be LayoutLMv3Settings.")
    if not callable(processor):
        raise ProcessorConfigurationError("processor must be callable.")
    expected_size = (record.image_dimensions.width, record.image_dimensions.height)
    if image.size != expected_size:
        raise ProcessorEncodingError(
            f"Image size {image.size} does not match processed dimensions {expected_size}."
        )
    image_processor = getattr(processor, "image_processor", None)
    if image_processor is None or getattr(image_processor, "apply_ocr", None) is not False:
        raise ProcessorConfigurationError("Processor must expose image_processor.apply_ocr=False.")
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is None or not getattr(tokenizer, "is_fast", False):
        raise ProcessorConfigurationError("Processor must use a fast tokenizer.")

    resolved_padding = settings.padding if padding is None else padding
    _validate_padding(resolved_padding)
    if image.mode != "RGB":
        # Some SROIE scans are grayscale; the image processor expects three channels.
        image = image.convert("RGB")
    words = [word.text for word in record.words]
    boxes = [
        list(
            normalize_layoutlm_box(
                word.box,
                image_width=record.image_dimensions.width,
                image_height=record.image_dimensions.height,
            )
        )
        for word in record.words
    ]
    encoded = processor(
        images=image,
        text=words,
        boxes=boxes,
        truncation=True,
        max_length=settings.max_length,
        stride=settings.stride,
        padding=resolved_padding,
        return_overflowing_tokens=settings.overflow_enabled,
        return_offsets_mapping=True,
        return_tensors=None,
    )
    return _build_windows(encoded, record)


def encode_processed_records(
    processor: Any,
    records_and_images: Iterable[tuple[ProcessedRecord, Image.Image]],
    settings: LayoutLMv3Settings,
    *,
    padding: bool | str | None = None,
) -> tuple[ModelInputWindow, ...]:
    """Encode records in caller-provided deterministic order."""

    if not isinstance(settings, LayoutLMv3Settings):
        raise ProcessorConfigurationError("settings must be LayoutLMv3Settings.")
    windows: list[ModelInputWindow] = []
    for record, image in records_and_images:
        windows.extend(
            encode_processed_record(
                processor,
                record,
                image,
                settings,
                padding=padding,
            )
        )
    return tuple(windows)


def _build_windows(encoded: Any, record: ProcessedRecord) -> tuple[ModelInputWindow, ...]:
    if not isinstance(encoded, Mapping):
        raise ProcessorEncodingError("Processor output must be a mapping.")
    required = {
        "attention_mask",
        "bbox",
        "input_ids",
        "offset_mapping",
        "overflow_to_sample_mapping",
        "pixel_values",
    }
    missing = sorted(required.difference(encoded))
    if missing:
        raise ProcessorEncodingError(
            f"Processor output is missing required fields: {', '.join(missing)}."
        )
    input_windows = _require_window_sequences(encoded["input_ids"], "input_ids")
    window_count = len(input_windows)
    overflow_mapping = _require_int_sequence(
        encoded["overflow_to_sample_mapping"],
        "overflow_to_sample_mapping",
    )
    if len(overflow_mapping) != window_count:
        raise ProcessorEncodingError(
            "overflow_to_sample_mapping must contain one entry per encoded window."
        )
    get_word_ids = getattr(encoded, "word_ids", None)
    if not callable(get_word_ids):
        raise ProcessorEncodingError(
            "Fast-tokenizer output must expose callable word_ids(batch_index)."
        )

    windows: list[ModelInputWindow] = []
    all_covered: set[int] = set()
    all_labeled: set[int] = set()
    for window_index, input_ids in enumerate(input_windows):
        sample_index = overflow_mapping[window_index]
        if sample_index != 0:
            raise ProcessorEncodingError(
                "Single-record encoding must map every overflow window to sample 0."
            )
        word_ids = get_word_ids(batch_index=window_index)
        if word_ids is None:
            raise ProcessorEncodingError("Fast tokenizer did not return word IDs.")
        source_word_indices = _validate_word_ids(word_ids, len(record.words))
        offsets = _window_value(encoded, "offset_mapping", window_index, window_count)
        attention_mask = _require_int_sequence(
            _window_value(encoded, "attention_mask", window_index, window_count),
            "attention_mask",
        )
        labels = _align_window_labels(
            record.bio_labels,
            source_word_indices,
            offsets,
            attention_mask,
        )
        covered = tuple(sorted({index for index in source_word_indices if index is not None}))
        all_covered.update(covered)
        all_labeled.update(
            word_id
            for word_id, label in zip(source_word_indices, labels, strict=True)
            if word_id is not None and label != IGNORE_INDEX
        )
        token_boxes = tuple(
            _validate_layoutlm_token_box(box)
            for box in _window_value(encoded, "bbox", window_index, window_count)
        )
        token_type_ids = None
        if "token_type_ids" in encoded:
            token_type_ids = _require_int_sequence(
                _window_value(encoded, "token_type_ids", window_index, window_count),
                "token_type_ids",
            )
        windows.append(
            ModelInputWindow(
                input_ids=tuple(input_ids),
                attention_mask=attention_mask,
                bbox=token_boxes,
                pixel_values=_pixel_values_for_sample(encoded["pixel_values"], sample_index),
                labels=labels,
                metadata=WindowMetadata(
                    document_id=record.document_id,
                    window_index=window_index,
                    overflow_to_sample_mapping=sample_index,
                    source_word_indices=source_word_indices,
                    covered_source_word_indices=covered,
                ),
                token_type_ids=token_type_ids,
            )
        )

    expected_word_indices = set(range(len(record.words)))
    if all_covered != expected_word_indices:
        missing_indices = sorted(expected_word_indices.difference(all_covered))
        raise ProcessorEncodingError(
            f"Tokenization silently dropped source word indices: {missing_indices}."
        )
    if all_labeled != expected_word_indices:
        missing_indices = sorted(expected_word_indices.difference(all_labeled))
        raise ProcessorEncodingError(
            "Tokenization did not retain a label-bearing first subword for source word "
            f"indices: {missing_indices}."
        )
    return tuple(windows)


def _align_window_labels(
    word_labels: Sequence[str],
    word_ids: tuple[int | None, ...],
    offsets: Sequence[Sequence[int]],
    attention_mask: tuple[int, ...],
) -> tuple[int, ...]:
    if len(offsets) != len(word_ids) or len(attention_mask) != len(word_ids):
        raise ProcessorEncodingError(
            "word IDs, offsets, and attention mask must have equal lengths."
        )
    labels: list[int] = []
    labeled_in_window: set[int] = set()
    for word_id, offset, attended in zip(word_ids, offsets, attention_mask, strict=True):
        if not _is_sequence(offset) or len(offset) != 2:
            raise ProcessorEncodingError("Each token offset must contain start and end values.")
        if any(isinstance(value, bool) or not isinstance(value, Integral) for value in offset):
            raise ProcessorEncodingError("Token offsets must be integers.")
        offset_start, offset_end = (int(value) for value in offset)
        if offset_start < 0 or offset_end < offset_start:
            raise ProcessorEncodingError("Token offsets must be non-negative and ordered.")
        if attended not in {0, 1}:
            raise ProcessorEncodingError("attention_mask values must be 0 or 1.")
        if attended == 0 or word_id is None:
            labels.append(IGNORE_INDEX)
            continue
        is_first_subword = offset_start == 0 and offset_end > offset_start
        if is_first_subword and word_id not in labeled_in_window:
            labels.append(LABEL2ID[word_labels[word_id]])
            labeled_in_window.add(word_id)
        else:
            labels.append(IGNORE_INDEX)
    return tuple(labels)


def _validate_word_ids(
    values: Sequence[int | None],
    word_count: int,
) -> tuple[int | None, ...]:
    result: list[int | None] = []
    for value in values:
        if value is None:
            result.append(None)
        elif isinstance(value, bool) or not isinstance(value, Integral):
            raise ProcessorEncodingError("Tokenizer word IDs must be integers or None.")
        elif not 0 <= int(value) < word_count:
            raise ProcessorEncodingError(f"Tokenizer returned out-of-range word ID {value}.")
        else:
            result.append(int(value))
    return tuple(result)


def _validate_layoutlm_token_box(value: Sequence[int]) -> tuple[int, int, int, int]:
    if not _is_sequence(value) or len(value) != 4:
        raise ProcessorEncodingError("Each token bounding box must contain four integers.")
    if any(isinstance(item, bool) or not isinstance(item, Integral) for item in value):
        raise ProcessorEncodingError("Token bounding box coordinates must be integers.")
    box = tuple(int(item) for item in value)
    if any(item < 0 or item > LAYOUTLM_BOX_MAX for item in box):
        raise ProcessorEncodingError("Token bounding boxes must stay within [0, 1000].")
    if box[0] > box[2] or box[1] > box[3]:
        raise ProcessorEncodingError("Token bounding boxes must use ordered coordinates.")
    return box


def _validate_image_dimensions(width: int, height: int) -> None:
    for name, value in (("width", width), ("height", height)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
            raise ProcessorEncodingError(f"Image {name} must be a positive integer.")


def _validate_padding(value: object) -> None:
    if value is False or (isinstance(value, str) and value in SUPPORTED_PADDING):
        return
    raise ProcessorConfigurationError(
        "Padding must be false, 'longest', or 'max_length'."
    )


def _require_window_sequences(value: Any, name: str) -> tuple[tuple[int, ...], ...]:
    if not _is_sequence(value) or not value:
        raise ProcessorEncodingError(f"{name} must contain at least one window.")
    windows: list[tuple[int, ...]] = []
    for window in value:
        windows.append(_require_int_sequence(window, name))
    return tuple(windows)


def _require_int_sequence(value: Any, name: str) -> tuple[int, ...]:
    if not _is_sequence(value):
        raise ProcessorEncodingError(f"{name} must be an integer sequence.")
    if any(isinstance(item, bool) or not isinstance(item, Integral) for item in value):
        raise ProcessorEncodingError(f"{name} must contain only integers.")
    return tuple(int(item) for item in value)


def _window_value(encoded: Any, key: str, window_index: int, window_count: int) -> Any:
    values = encoded[key]
    if not _is_sequence(values) or len(values) != window_count:
        raise ProcessorEncodingError(f"{key} must contain one value per encoded window.")
    return values[window_index]


def _pixel_values_for_sample(pixel_values: Any, sample_index: int) -> Any:
    try:
        return pixel_values[sample_index]
    except (IndexError, KeyError, TypeError) as error:
        raise ProcessorEncodingError(
            "pixel_values must contain one image tensor per source sample."
        ) from error


def _is_sequence(value: object) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray))
