"""End-to-end inference pipeline for extracting key information from raw invoices."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from invoice_ai.data.alignment import ENTITY_FIELDS
from invoice_ai.evaluation.decoding import (
    EntitySpan,
    extract_spans,
    labels_from_probabilities,
    select_value,
    word_probabilities,
)
from invoice_ai.export.loader import ExportedArtifact, load_exported_model
from invoice_ai.inference.encoding import (
    InferenceEncodingSettings,
    encode_unannotated_image,
)
from invoice_ai.inference.errors import InferenceError, InferenceValidationError
from invoice_ai.inference.ocr.base import Box, OcrEngine, OcrResult
from invoice_ai.inference.ocr.factory import get_ocr_engine
from invoice_ai.inference.postprocess import postprocess_entities
from invoice_ai.modeling.processor import ModelInputWindow

LOGGER = logging.getLogger(__name__)
PREDICTION_BATCH_SIZE = 4


@dataclass(frozen=True, slots=True)
class InferenceResult:
    """Structured extraction result for a single invoice image."""

    entities: dict[str, str | None]
    confidence: dict[str, float | None]
    spans: list[EntitySpan]
    ocr_word_count: int
    ocr_result: OcrResult

    @property
    def words(self) -> tuple[str, ...]:
        return self.ocr_result.words

    @property
    def boxes(self) -> tuple[Box, ...]:
        return self.ocr_result.boxes

    def to_dict(self) -> dict[str, Any]:
        """Convert result to clean JSON-serializable dictionary."""
        return {
            "entities": dict(self.entities),
            "confidence": dict(self.confidence),
            "spans": [span.to_dict() for span in self.spans],
            "ocr_word_count": self.ocr_word_count,
        }


class InvoicePredictor:
    """End-to-end coordinator: raw image -> OCR -> LayoutLMv3 -> BIO decode -> 4 fields."""

    def __init__(
        self,
        model: Any,
        processor: Any,
        metadata: dict[str, Any] | None = None,
        *,
        ocr_engine: OcrEngine | None = None,
        encoding_settings: InferenceEncodingSettings | None = None,
        device: str | None = None,
        predict_fn: Callable[[Sequence[ModelInputWindow]], Sequence[Sequence[Sequence[float]]]]
        | None = None,
    ) -> None:
        self.model = model
        self.processor = processor
        self.metadata = metadata or {}
        self.ocr_engine = ocr_engine or get_ocr_engine("mock")
        self.encoding_settings = encoding_settings or InferenceEncodingSettings()
        self.device = device or "cpu"
        self._predict_fn = predict_fn

    def predict(
        self,
        image: Image.Image | str | Path,
        *,
        ocr_engine: OcrEngine | None = None,
    ) -> InferenceResult:
        """Run full extraction pipeline on a raw invoice image.

        Args:
            image: PIL Image or file path to an image.
            ocr_engine: Optional override for the OCR engine.

        Returns:
            InferenceResult containing extracted entities, confidence scores, and spans.
        """
        pil_image = self._load_image(image)
        active_ocr_engine = ocr_engine or self.ocr_engine

        # 1. OCR Extraction
        ocr_result = active_ocr_engine.extract(pil_image)

        # Handle blank image with 0 words
        if len(ocr_result) == 0:
            return InferenceResult(
                entities={field: None for field in ENTITY_FIELDS},
                confidence={field: None for field in ENTITY_FIELDS},
                spans=[],
                ocr_word_count=0,
                ocr_result=ocr_result,
            )

        # 2. LayoutLMv3 Encoding
        windows = encode_unannotated_image(
            processor=self.processor,
            image=pil_image,
            ocr_result=ocr_result,
            settings=self.encoding_settings,
        )

        # 3. Model Forward Pass
        probabilities = self._run_model_forward(windows)

        # 4. Decoding and entity span assembly
        word_probs = word_probabilities(windows, probabilities, len(ocr_result.words))
        word_labels = labels_from_probabilities(word_probs)
        spans = extract_spans(word_labels, ocr_result.words, word_probs)

        # 5. Field selection
        entities: dict[str, str | None] = {}
        confidence: dict[str, float | None] = {}
        for field in ENTITY_FIELDS:
            selected = select_value(spans, field)
            if selected is not None:
                entities[field] = selected.text
                confidence[field] = round(selected.score, 4)
            else:
                entities[field] = None
                confidence[field] = None

        return InferenceResult(
            entities=postprocess_entities(entities),
            confidence=confidence,
            spans=spans,
            ocr_word_count=len(ocr_result.words),
            ocr_result=ocr_result,
        )

    def _load_image(self, image: Image.Image | str | Path) -> Image.Image:
        if isinstance(image, Image.Image):
            return image
        if isinstance(image, (str, Path)):
            path = Path(image)
            if not path.is_file():
                raise InferenceValidationError(f"Image file does not exist: {path}.")
            try:
                return Image.open(path)
            except Exception as error:
                raise InferenceValidationError(
                    f"Failed to open image from {path}: {error}."
                ) from error
        raise InferenceValidationError(
            f"image must be a PIL.Image.Image or a valid path; got {type(image)}."
        )

    def _run_model_forward(
        self,
        windows: Sequence[ModelInputWindow],
    ) -> list[list[list[float]]]:
        if self._predict_fn is not None:
            return [list(w) for w in self._predict_fn(windows)]

        # If callable model passed directly as predict function
        if callable(self.model) and not hasattr(self.model, "forward"):
            return [list(w) for w in self.model(windows)]

        try:
            import torch

            from invoice_ai.training.collator import LayoutLMv3DataCollator

            tokenizer = getattr(self.processor, "tokenizer", None)
            collator = LayoutLMv3DataCollator(tokenizer=tokenizer)
            device = torch.device(self.device)

            if hasattr(self.model, "to"):
                self.model.to(device)
            if hasattr(self.model, "eval"):
                self.model.eval()

            all_probabilities: list[list[list[float]]] = []

            for start in range(0, len(windows), PREDICTION_BATCH_SIZE):
                chunk = windows[start : start + PREDICTION_BATCH_SIZE]
                batch = collator([window.model_inputs() for window in chunk])
                batch.pop("labels", None)

                with torch.no_grad():
                    inputs = {k: v.to(device) for k, v in batch.items()}
                    outputs = self.model(**inputs)
                    logits = getattr(outputs, "logits", outputs)

                probs = logits.float().softmax(dim=-1).cpu().tolist()
                for window, prob_matrix in zip(chunk, probs, strict=True):
                    all_probabilities.append(prob_matrix[: len(window.input_ids)])

            return all_probabilities

        except ImportError as error:
            raise InferenceError(
                "PyTorch is required for running model forward pass. "
                "Install with 'pip install torch' or pass a custom predict_fn."
            ) from error
        except Exception as error:
            raise InferenceError(f"Model forward pass failed: {error}.") from error


def load_predictor(
    export_dir: str | Path,
    *,
    ocr_engine_name: str = "mock",
    device: str | None = None,
    load_weights: bool = True,
    model_loader: Callable[[Path], Any] | None = None,
    processor_loader: Callable[[Path], Any] | None = None,
    predict_fn: Callable[[Sequence[ModelInputWindow]], Sequence[Sequence[Sequence[float]]]]
    | None = None,
    **ocr_kwargs: Any,
) -> InvoicePredictor:
    """Load an exported artifact from disk and build an InvoicePredictor.

    Args:
        export_dir: Directory containing exported model, processor, and metadata.
        ocr_engine_name: Name of the OCR engine ('mock', 'tesseract', or 'paddle').
        device: Target execution device ('cpu', 'cuda').
        load_weights: Whether to load weights into memory.
        model_loader: Optional callable to inject custom model loading.
        processor_loader: Optional callable to inject custom processor loading.
        predict_fn: Optional callable to inject inference forward pass.
        **ocr_kwargs: Additional keyword arguments for OCR engine instantiation.

    Returns:
        Configured InvoicePredictor ready to extract data from raw images.
    """
    artifact: ExportedArtifact = load_exported_model(
        export_dir,
        load_weights=load_weights,
        device=device,
        model_loader=model_loader,
        processor_loader=processor_loader,
    )

    ocr_engine = get_ocr_engine(ocr_engine_name, **ocr_kwargs)

    return InvoicePredictor(
        model=artifact.model,
        processor=artifact.processor,
        metadata=artifact.metadata,
        ocr_engine=ocr_engine,
        device=device,
        predict_fn=predict_fn,
    )
