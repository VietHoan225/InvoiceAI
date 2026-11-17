"""Preprocessing and encoding of unannotated raw images and OCR results for LayoutLMv3."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from PIL import Image

from invoice_ai.inference.errors import InferenceValidationError
from invoice_ai.inference.ocr.base import OcrResult
from invoice_ai.modeling.processor import (
    IGNORE_INDEX,
    LayoutLMv3Settings,
    ModelInputWindow,
    WindowMetadata,
    normalize_layoutlm_box,
)

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class InferenceEncodingSettings:
    """Configuration for inference encoding and sliding window splitting."""

    max_length: int = 512
    stride: int = 128
    overflow_enabled: bool = True
    padding: bool | str = False
    coordinate_box_max: int = 1000


def encode_unannotated_image(
    processor: Any,
    image: Image.Image,
    ocr_result: OcrResult,
    settings: InferenceEncodingSettings | LayoutLMv3Settings | None = None,
    *,
    document_id: str = "unannotated",
    padding: bool | str | None = None,
) -> tuple[ModelInputWindow, ...]:
    """Convert a raw image and its OCR results into LayoutLMv3 ModelInputWindows.

    Features:
    - Normalizes raw OCR bounding boxes to [0, 1000] scale based on image dimensions.
    - Handles multi-window sliding overflow (stride 128, max_length 512) for long receipts.
    - Maintains provenance tracking via source_word_indices for downstream span decoding.
    - Assigns dummy first-subword labels (0) and IGNORE_INDEX (-100) to subwords and special
      tokens so evaluation/decoding.py functions can be directly reused.

    Args:
        processor: LayoutLMv3Processor or compatible callable with word_ids() support.
        image: PIL Image of the invoice/receipt.
        ocr_result: Extracted OCR words and bounding boxes in reading order.
        settings: Encoding settings or LayoutLMv3Settings; defaults to standard 512/128 stride.
        document_id: Identifier for provenance tracking.
        padding: Optional padding mode override ('longest', 'max_length', False).

    Returns:
        Tuple of ModelInputWindow instances ready for model forward pass.
    """
    if not isinstance(image, Image.Image):
        raise InferenceValidationError(f"image must be a PIL.Image.Image; got {type(image)}.")

    if not isinstance(ocr_result, OcrResult):
        raise InferenceValidationError(
            f"ocr_result must be an OcrResult instance; got {type(ocr_result)}."
        )

    if len(ocr_result) == 0:
        raise InferenceValidationError("Cannot encode inference input with empty OCR result.")

    if not callable(processor):
        raise InferenceValidationError("processor must be a callable processor.")

    # Resolve settings
    if settings is None:
        resolved_settings = InferenceEncodingSettings()
    elif isinstance(settings, (InferenceEncodingSettings, LayoutLMv3Settings)):
        resolved_settings = settings
    else:
        raise InferenceValidationError(
            f"settings must be InferenceEncodingSettings or LayoutLMv3Settings; "
            f"got {type(settings)}."
        )

    resolved_padding = (
        resolved_settings.padding if padding is None else padding
    )

    # Ensure 3-channel RGB image
    processed_image = image.convert("RGB") if image.mode != "RGB" else image
    img_w, img_h = processed_image.size

    # Normalize boxes to LayoutLMv3 [0, 1000] coordinate space
    try:
        normalized_boxes = [
            list(normalize_layoutlm_box(box, image_width=img_w, image_height=img_h))
            for box in ocr_result.boxes
        ]
    except Exception as error:
        raise InferenceValidationError(f"Failed to normalize OCR boxes: {error}.") from error

    words = list(ocr_result.words)

    try:
        encoded = processor(
            images=processed_image,
            text=words,
            boxes=normalized_boxes,
            truncation=True,
            max_length=resolved_settings.max_length,
            stride=resolved_settings.stride,
            padding=resolved_padding,
            return_overflowing_tokens=resolved_settings.overflow_enabled,
            return_offsets_mapping=True,
            return_tensors=None,
        )
    except Exception as error:
        raise InferenceValidationError(
            f"LayoutLMv3 processor call failed: {error}."
        ) from error

    return _build_unannotated_windows(
        encoded=encoded,
        words=words,
        document_id=document_id,
    )


def _build_unannotated_windows(
    encoded: Any,
    words: Sequence[str],
    document_id: str,
) -> tuple[ModelInputWindow, ...]:
    """Parse processor output into ModelInputWindows with dummy first-subword labels."""
    if not isinstance(encoded, Mapping):
        raise InferenceValidationError("Processor output must be a mapping.")

    required_keys = {
        "attention_mask",
        "bbox",
        "input_ids",
        "offset_mapping",
        "overflow_to_sample_mapping",
        "pixel_values",
    }
    missing = sorted(required_keys.difference(encoded))
    if missing:
        raise InferenceValidationError(
            f"Processor output is missing required fields: {', '.join(missing)}."
        )

    input_windows = encoded["input_ids"]
    window_count = len(input_windows)
    overflow_mapping = encoded["overflow_to_sample_mapping"]

    if len(overflow_mapping) != window_count:
        raise InferenceValidationError(
            "overflow_to_sample_mapping must contain one entry per encoded window."
        )

    get_word_ids = getattr(encoded, "word_ids", None)
    if not callable(get_word_ids):
        raise InferenceValidationError(
            "Fast-tokenizer output must expose callable word_ids(batch_index)."
        )

    windows: list[ModelInputWindow] = []
    all_covered: set[int] = set()
    all_labeled: set[int] = set()

    for window_index in range(window_count):
        sample_index = int(overflow_mapping[window_index])
        raw_word_ids = get_word_ids(batch_index=window_index)
        if raw_word_ids is None:
            raise InferenceValidationError("Tokenizer did not return word IDs for window.")

        word_ids = tuple(None if w is None else int(w) for w in raw_word_ids)
        attention_mask = tuple(int(x) for x in encoded["attention_mask"][window_index])
        input_ids = tuple(int(x) for x in encoded["input_ids"][window_index])
        offsets = encoded["offset_mapping"][window_index]
        boxes = tuple(
            tuple(int(c) for c in box)
            for box in encoded["bbox"][window_index]
        )

        labels: list[int] = []
        labeled_in_window: set[int] = set()

        for pos, word_id in enumerate(word_ids):
            attended = attention_mask[pos]
            offset = offsets[pos]
            offset_start = int(offset[0])
            offset_end = int(offset[1])

            if attended == 0 or word_id is None:
                labels.append(IGNORE_INDEX)
                continue

            is_first_subword = (offset_start == 0 and offset_end > offset_start)
            if is_first_subword and word_id not in labeled_in_window:
                labels.append(0)  # Dummy label (index 0) indicating first subword to evaluate
                labeled_in_window.add(word_id)
            else:
                labels.append(IGNORE_INDEX)

        covered = tuple(sorted({idx for idx in word_ids if idx is not None}))
        all_covered.update(covered)
        all_labeled.update(labeled_in_window)

        pixel_values = (
            encoded["pixel_values"][sample_index]
            if isinstance(encoded["pixel_values"], (list, tuple))
            else encoded["pixel_values"]
        )

        token_type_ids = None
        if "token_type_ids" in encoded:
            token_type_ids = tuple(
                int(x) for x in encoded["token_type_ids"][window_index]
            )

        metadata = WindowMetadata(
            document_id=document_id,
            window_index=window_index,
            overflow_to_sample_mapping=sample_index,
            source_word_indices=word_ids,
            covered_source_word_indices=covered,
        )

        windows.append(
            ModelInputWindow(
                input_ids=input_ids,
                attention_mask=attention_mask,
                bbox=boxes,  # type: ignore[arg-type]
                pixel_values=pixel_values,
                labels=tuple(labels),
                metadata=metadata,
                token_type_ids=token_type_ids,
            )
        )

    expected_words = set(range(len(words)))
    if all_covered != expected_words:
        missing_covered = sorted(expected_words.difference(all_covered))
        raise InferenceValidationError(
            f"Sliding window tokenization dropped source words: {missing_covered}."
        )

    if all_labeled != expected_words:
        missing_labeled = sorted(expected_words.difference(all_labeled))
        raise InferenceValidationError(
            f"Some words do not have a label-bearing first subword: {missing_labeled}."
        )

    return tuple(windows)
