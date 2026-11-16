"""Evaluate a trained checkpoint on one prepared split."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from invoice_ai.data.alignment import ENTITY_FIELDS, AlignmentStatus
from invoice_ai.data.dataset import PreparationSettings, ProcessedRecord, prepare_dataset
from invoice_ai.data.download import DatasetSource, load_huggingface_dataset
from invoice_ai.data.ocr_files import apply_configured_ocr
from invoice_ai.evaluation.decoding import (
    extract_spans,
    labels_from_probabilities,
    select_value,
    word_probabilities,
)
from invoice_ai.evaluation.errors import EvaluationError
from invoice_ai.evaluation.metrics import PRIMARY_METRIC, ReceiptEvaluation, evaluate_receipts
from invoice_ai.logging import configure_logging
from invoice_ai.modeling import (
    NUM_LABELS,
    LayoutLMv3Settings,
    ModelInputWindow,
    load_layoutlmv3_processor,
)
from invoice_ai.training.callbacks import RUN_METADATA_FILENAME
from invoice_ai.training.collator import LayoutLMv3DataCollator
from invoice_ai.training.config import validate_output_directory
from invoice_ai.training.runner import _encode_split, _LazyImageLookup

LOGGER = logging.getLogger(__name__)

METRICS_FILENAME = "metrics.json"
PREDICTIONS_FILENAME = "predictions.jsonl"
SPLITS = ("train", "validation", "test")
PREDICTION_BATCH_SIZE = 4

Probabilities = list[list[list[float]]]
Predictor = Callable[[Sequence[ModelInputWindow]], Probabilities]
PredictorLoader = Callable[[Path, Any], Predictor]


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    """Where the report was written and its headline numbers."""

    output_dir: Path
    report: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary."""

        micro = self.report["field_exact_match"]["micro"]
        return {
            "output_dir": str(self.output_dir),
            "primary_metric": self.report["primary_metric"],
            "precision": micro["precision"],
            "recall": micro["recall"],
            "split": self.report["split"],
        }


def verify_checkpoint_provenance(
    checkpoint: Path,
    *,
    fingerprint: str,
    model_settings: LayoutLMv3Settings,
) -> dict[str, Any]:
    """Require the checkpoint to come from the same prepared data and base model.

    The validation split is chosen by the preparation settings, so a checkpoint trained
    on different preparation could have seen these receipts during training.
    """

    path = checkpoint / RUN_METADATA_FILENAME
    if not path.is_file():
        raise EvaluationError(f"Checkpoint is missing {RUN_METADATA_FILENAME}: {path}.")
    try:
        stored = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise EvaluationError(f"Checkpoint metadata is unreadable: {path}.") from error
    trained_fingerprint = stored.get("dataset", {}).get("preprocessing_fingerprint")
    if trained_fingerprint != fingerprint:
        raise EvaluationError(
            "Checkpoint was trained on different prepared data "
            f"({trained_fingerprint} != {fingerprint}); its validation split may differ."
        )
    model = stored.get("model", {})
    expected = {
        "model_id": model_settings.model_id,
        "model_revision": model_settings.model_revision,
        "num_labels": NUM_LABELS,
    }
    for key, value in expected.items():
        if model.get(key) != value:
            raise EvaluationError(f"Checkpoint model {key} {model.get(key)!r} != {value!r}.")
    return {
        "checkpoint_git": stored.get("git"),
        "preprocessing_fingerprint": trained_fingerprint,
        "verified": True,
    }


def load_checkpoint_predictor(checkpoint: Path, processor: Any) -> Predictor:
    """Load the fine-tuned model and return a function from windows to probabilities."""

    try:
        import torch
        from transformers import LayoutLMv3ForTokenClassification
    except ImportError as error:
        raise EvaluationError("PyTorch is required for evaluation; install the extra.") from error
    tokenizer = processor.tokenizer
    if getattr(tokenizer, "padding_side", None) != "right":
        raise EvaluationError("Evaluation requires right-padded batches.")
    model = LayoutLMv3ForTokenClassification.from_pretrained(str(checkpoint))
    if model.config.num_labels != NUM_LABELS:
        raise EvaluationError(
            f"Checkpoint has {model.config.num_labels} labels, not {NUM_LABELS}."
        )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    collator = LayoutLMv3DataCollator(tokenizer=tokenizer)
    LOGGER.info("Evaluating on %s", device)

    def predict(windows: Sequence[ModelInputWindow]) -> Probabilities:
        results: Probabilities = []
        for start in range(0, len(windows), PREDICTION_BATCH_SIZE):
            chunk = windows[start : start + PREDICTION_BATCH_SIZE]
            batch = collator([window.model_inputs() for window in chunk])
            batch.pop("labels")
            with torch.no_grad():
                logits = model(**{name: value.to(device) for name, value in batch.items()}).logits
            rows = logits.float().softmax(dim=-1).cpu().tolist()
            results.extend(
                row[: len(window.input_ids)] for window, row in zip(chunk, rows, strict=True)
            )
        return results

    return predict


def run_evaluation(
    config: Mapping[str, Any],
    checkpoint: Path,
    *,
    split: str = "validation",
    output_dir: Path | None = None,
    verify_provenance: bool = True,
    dataset_loader: Callable[[str, str, Path], Mapping[str, Any]] | None = None,
    processor_loader: Callable[[LayoutLMv3Settings], Any] | None = None,
    predictor_loader: PredictorLoader | None = None,
    window_encoder: Callable[..., Sequence[ModelInputWindow]] | None = None,
) -> EvaluationResult:
    """Evaluate ``checkpoint`` on ``split`` and write ``metrics.json`` and predictions."""

    if split not in SPLITS:
        raise EvaluationError(f"split must be one of {SPLITS}.")
    evaluation = config.get("evaluation")
    if not isinstance(evaluation, Mapping) or evaluation.get("primary_metric") != PRIMARY_METRIC:
        raise EvaluationError(f"evaluation.primary_metric must be '{PRIMARY_METRIC}'.")
    checkpoint = Path(checkpoint)
    if not checkpoint.is_dir():
        raise EvaluationError(f"Checkpoint directory does not exist: {checkpoint}.")
    destination = validate_output_directory(
        output_dir or Path("artifacts") / "evaluation" / f"{checkpoint.name}-{split}"
    )
    if (destination / METRICS_FILENAME).exists():
        raise EvaluationError(
            f"{destination / METRICS_FILENAME} already exists; choose a new directory."
        )

    logging_config = config.get("logging", {})
    configure_logging(str(logging_config.get("level", "INFO")))
    model_settings = LayoutLMv3Settings.from_config(config)
    source = DatasetSource.from_config(config)
    preparation = PreparationSettings.from_config(config)

    source.cache_dir.mkdir(parents=True, exist_ok=True)
    load_dataset = dataset_loader or load_huggingface_dataset
    source_dataset = load_dataset(source.repository, source.revision, source.cache_dir)
    source_dataset, ocr_provenance = apply_configured_ocr(source_dataset, config, source)
    prepared = prepare_dataset(source_dataset, replace(preparation, ocr_source=ocr_provenance))
    records = prepared.records_for(split)
    ocr_text_source = prepared.manifest["splits"][split]["ocr_text_source"]
    if ocr_text_source == "dataset_words":
        LOGGER.warning(
            "Split '%s' uses the truncated dataset words; address answers cannot be recovered.",
            split,
        )

    provenance: dict[str, Any] = {"verified": False}
    if verify_provenance:
        provenance = verify_checkpoint_provenance(
            checkpoint, fingerprint=prepared.fingerprint, model_settings=model_settings
        )
    else:
        LOGGER.warning("Checkpoint provenance was NOT verified; results may be contaminated.")

    processor = (processor_loader or load_layoutlmv3_processor)(model_settings)
    if window_encoder is None:
        windows = _encode_split(
            prepared,
            split,
            images=_LazyImageLookup(source_dataset),
            processor=processor,
            model_settings=model_settings,
        )
    else:
        windows = window_encoder(prepared, split, processor, model_settings, source_dataset)
    predict = (predictor_loader or load_checkpoint_predictor)(checkpoint, processor)
    probabilities = predict(windows)

    receipts, predictions = _score_records(records, windows, probabilities)
    report = {
        "checkpoint": checkpoint.name,
        "fingerprint": prepared.fingerprint,
        "ocr_text_source": ocr_text_source,
        "provenance": provenance,
        "split": split,
        "window_count": len(windows),
        **evaluate_receipts(receipts),
    }
    destination.mkdir(parents=True, exist_ok=True)
    (destination / METRICS_FILENAME).write_text(
        json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (destination / PREDICTIONS_FILENAME).write_text(
        "".join(json.dumps(i, ensure_ascii=False, sort_keys=True) + "\n" for i in predictions),
        encoding="utf-8",
    )
    LOGGER.info("Wrote %s", destination / METRICS_FILENAME)
    return EvaluationResult(output_dir=destination, report=report)


def _score_records(
    records: Sequence[ProcessedRecord],
    windows: Sequence[ModelInputWindow],
    probabilities: Probabilities,
) -> tuple[list[ReceiptEvaluation], list[dict[str, Any]]]:
    by_document: dict[str, list[int]] = {}
    for index, window in enumerate(windows):
        by_document.setdefault(window.metadata.document_id, []).append(index)
    receipts: list[ReceiptEvaluation] = []
    predictions: list[dict[str, Any]] = []
    for record in records:
        indices = by_document.get(record.document_id)
        if not indices:
            raise EvaluationError(f"No windows were produced for '{record.document_id}'.")
        texts = [word.text for word in record.words]
        word_probs = word_probabilities(
            [windows[i] for i in indices], [probabilities[i] for i in indices], len(texts)
        )
        labels = labels_from_probabilities(word_probs)
        predicted = extract_spans(labels, texts, word_probs)
        gold = extract_spans(record.bio_labels, texts)
        gold_values = record.original_entities.to_dict()
        selected = {field: select_value(predicted, field) for field in ENTITY_FIELDS}
        recoverable = {
            audit.field: audit.status is not AlignmentStatus.UNMATCHED
            for audit in record.alignment_audit
        }
        receipts.append(
            ReceiptEvaluation(
                document_id=record.document_id,
                gold_spans=tuple(gold),
                predicted_spans=tuple(predicted),
                gold_values=gold_values,
                predicted_values=selected,
                recoverable=recoverable,
            )
        )
        predictions.append(
            {
                "document_id": record.document_id,
                "gold": gold_values,
                "predicted": {
                    field: (span.to_dict() if span else None) for field, span in selected.items()
                },
                "spans": [span.to_dict() for span in predicted],
            }
        )
    return receipts, predictions
