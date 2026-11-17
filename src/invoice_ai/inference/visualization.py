"""Visualization of extracted invoice entities and bounding boxes on raw images."""

from __future__ import annotations

import logging
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from invoice_ai.inference.errors import InferenceValidationError
from invoice_ai.inference.pipeline import InferenceResult

LOGGER = logging.getLogger(__name__)

# Distinct colors for the 4 SROIE fields
FIELD_COLORS: dict[str, tuple[int, int, int]] = {
    "company": (40, 167, 69),    # 🟢 Green
    "address": (255, 179, 0),    # 🟡 Amber / Yellow
    "date": (0, 123, 255),       # 🔵 Blue
    "total": (220, 53, 69),      # 🔴 Red
}
DEFAULT_COLOR: tuple[int, int, int] = (108, 117, 125)  # Gray fallback


def visualize_prediction(
    image: Image.Image | str | Path,
    prediction: InferenceResult,
    *,
    save_path: str | Path | None = None,
    line_width: int = 3,
    draw_confidence: bool = True,
    draw_all_ocr_boxes: bool = False,
) -> Image.Image:
    """Draw colorful bounding boxes and field labels on an invoice image.

    Args:
        image: Original PIL Image or path to image file.
        prediction: InferenceResult returned by InvoicePredictor.
        save_path: Optional path to save the annotated image.
        line_width: Thickness of bounding box borders.
        draw_confidence: Whether to include score in label tag.
        draw_all_ocr_boxes: If True, draw light gray boxes around non-entity OCR words.

    Returns:
        Annotated copy of the PIL Image.
    """
    if isinstance(image, (str, Path)):
        img_path = Path(image)
        if not img_path.is_file():
            raise InferenceValidationError(f"Image path does not exist: {img_path}.")
        try:
            pil_image = Image.open(img_path).convert("RGB")
        except Exception as error:
            raise InferenceValidationError(
                f"Failed to open image from {img_path}: {error}."
            ) from error
    elif isinstance(image, Image.Image):
        pil_image = image.convert("RGB")
    else:
        raise InferenceValidationError(
            f"image must be a PIL.Image.Image or a valid path; got {type(image)}."
        )

    if not isinstance(prediction, InferenceResult):
        raise InferenceValidationError(
            f"prediction must be an InferenceResult; got {type(prediction)}."
        )

    # Work on a copy
    annotated = pil_image.copy()
    draw = ImageDraw.Draw(annotated)
    font = ImageFont.load_default()

    boxes = prediction.boxes

    # Optionally draw non-entity words in subtle gray
    if draw_all_ocr_boxes:
        for box in boxes:
            draw.rectangle(list(box), outline=(220, 220, 220), width=1)

    # Draw entity spans
    for span in prediction.spans:
        color = FIELD_COLORS.get(span.field.lower(), DEFAULT_COLOR)
        span_boxes = [
            boxes[idx]
            for idx in range(span.word_start, min(span.word_end, len(boxes)))
        ]

        if not span_boxes:
            continue

        # Draw box for each word in the entity
        for box in span_boxes:
            draw.rectangle(list(box), outline=color, width=line_width)

        # Place label badge above the top-leftmost word
        top_box = min(span_boxes, key=lambda b: (b[1], b[0]))
        x0, y0 = top_box[0], top_box[1]

        score_text = f" {span.score:.2f}" if draw_confidence else ""
        label_text = f"{span.field.upper()}{score_text}"

        # Get text bounding box for background badge
        text_bbox = draw.textbbox((x0, y0), label_text, font=font)
        text_w = text_bbox[2] - text_bbox[0]
        text_h = text_bbox[3] - text_bbox[1]

        badge_y0 = max(0, y0 - text_h - 4)
        badge_y1 = badge_y0 + text_h + 4
        badge_x0 = x0
        badge_x1 = x0 + text_w + 6

        # Draw filled background badge and white text
        draw.rectangle([badge_x0, badge_y0, badge_x1, badge_y1], fill=color)
        draw.text(
            (badge_x0 + 3, badge_y0 + 2),
            label_text,
            fill=(255, 255, 255),
            font=font,
        )

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        annotated.save(out_path)
        LOGGER.info("Saved annotated invoice image to %s", out_path)

    return annotated
