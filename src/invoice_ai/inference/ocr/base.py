"""Base abstractions and protocols for OCR engines."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Integral
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from invoice_ai.inference.errors import InferenceValidationError

if TYPE_CHECKING:
    from PIL import Image

Box = tuple[int, int, int, int]


@dataclass(frozen=True, slots=True)
class OcrResult:
    """Standardized output of an OCR extraction containing words and coordinates."""

    words: tuple[str, ...]
    boxes: tuple[Box, ...]

    def __post_init__(self) -> None:
        if isinstance(self.words, (str, bytes, bytearray)) or not isinstance(
            self.words, Sequence
        ):
            raise InferenceValidationError("OCR words must be a sequence of strings.")
        if isinstance(self.boxes, (str, bytes, bytearray)) or not isinstance(
            self.boxes, Sequence
        ):
            raise InferenceValidationError("OCR boxes must be a sequence of 4-tuples.")

        if len(self.words) != len(self.boxes):
            raise InferenceValidationError(
                f"OCR words and boxes must have equal lengths "
                f"({len(self.words)} != {len(self.boxes)})."
            )

        validated_words: list[str] = []
        for index, word in enumerate(self.words):
            if not isinstance(word, str) or not word.strip():
                raise InferenceValidationError(
                    f"OCR word at index {index} must be a non-empty string; got {word!r}."
                )
            validated_words.append(word.strip())

        validated_boxes: list[Box] = []
        for index, box in enumerate(self.boxes):
            if isinstance(box, (str, bytes, bytearray)) or not isinstance(box, Sequence):
                raise InferenceValidationError(
                    f"OCR box at index {index} must be a sequence of four integers."
                )
            if len(box) != 4:
                raise InferenceValidationError(
                    f"OCR box at index {index} must contain four coordinates; got {box}."
                )
            if any(
                isinstance(coord, bool) or not isinstance(coord, Integral)
                for coord in box
            ):
                raise InferenceValidationError(
                    f"OCR box coordinates at index {index} must be integers; got {box}."
                )
            x0, y0, x1, y1 = (int(coord) for coord in box)
            if min(x0, y0, x1, y1) < 0:
                raise InferenceValidationError(
                    f"OCR box at index {index} coordinates must be non-negative; got {box}."
                )
            if x0 > x1 or y0 > y1:
                raise InferenceValidationError(
                    f"OCR box at index {index} must have ordered coordinates "
                    f"[x0, y0, x1, y1]; got {box}."
                )
            validated_boxes.append((x0, y0, x1, y1))

        object.__setattr__(self, "words", tuple(validated_words))
        object.__setattr__(self, "boxes", tuple(validated_boxes))

    def __len__(self) -> int:
        return len(self.words)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of the OCR result."""
        return {
            "words": list(self.words),
            "boxes": [list(b) for b in self.boxes],
        }


@runtime_checkable
class OcrEngine(Protocol):
    """Protocol defining the interface for OCR engines."""

    def extract(self, image: Image.Image) -> OcrResult:
        """Extract lexical words and bounding boxes from an image.

        Args:
            image: A PIL Image object.

        Returns:
            An OcrResult with words and bounding boxes in reading order.
        """
        ...
