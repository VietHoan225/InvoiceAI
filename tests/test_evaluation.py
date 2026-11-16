from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest
import yaml

from invoice_ai.evaluation import (
    EntitySpan,
    EvaluationError,
    ReceiptEvaluation,
    evaluate_receipts,
    extract_spans,
    field_exact_match_metrics,
    labels_from_probabilities,
    run_evaluation,
    select_value,
    span_metrics,
    verify_checkpoint_provenance,
    word_probabilities,
)
from invoice_ai.modeling import (
    LABEL2ID,
    NUM_LABELS,
    LayoutLMv3Settings,
    ModelInputWindow,
    WindowMetadata,
)

REVISION = "bffe40c26759f3376ec2b3ae9031dbba54cd587c"


def one_hot(label: str, confidence: float = 1.0) -> list[float]:
    rest = (1.0 - confidence) / (NUM_LABELS - 1)
    row = [rest] * NUM_LABELS
    row[LABEL2ID[label]] = confidence
    return row


def make_window(
    word_indices: tuple[int | None, ...],
    labels: tuple[int, ...],
    document_id: str = "doc",
) -> ModelInputWindow:
    size = len(word_indices)
    return ModelInputWindow(
        input_ids=tuple(range(size)),
        attention_mask=(1,) * size,
        bbox=((0, 0, 0, 0),) * size,
        pixel_values=[[[0.0]]],
        labels=labels,
        metadata=WindowMetadata(
            document_id=document_id,
            window_index=0,
            overflow_to_sample_mapping=0,
            source_word_indices=word_indices,
            covered_source_word_indices=tuple(i for i in word_indices if i is not None),
        ),
    )


# ---------------------------------------------------------------- decoding
def test_word_probabilities_use_only_first_subword_tokens_and_average_windows() -> None:
    first = make_window((None, 0, 0, 1), (-100, 0, -100, 0))
    second = make_window((None, 1), (-100, 0))
    rows_first = [one_hot("O"), one_hot("B-TOTAL"), one_hot("O"), one_hot("O")]
    rows_second = [one_hot("O"), one_hot("B-DATE")]

    probs = word_probabilities([first, second], [rows_first, rows_second], word_count=3)

    assert probs[0] is not None and probs[0][LABEL2ID["B-TOTAL"]] == 1.0
    assert probs[1] is not None
    assert probs[1][LABEL2ID["O"]] == pytest.approx(0.5)
    assert probs[1][LABEL2ID["B-DATE"]] == pytest.approx(0.5)
    assert probs[2] is None
    assert labels_from_probabilities(probs) == ["B-TOTAL", "O", "O"]


def test_word_probabilities_reject_mismatched_inputs() -> None:
    window = make_window((None, 0), (-100, 0))
    with pytest.raises(EvaluationError, match="exactly one probability matrix"):
        word_probabilities([window], [], word_count=1)
    with pytest.raises(EvaluationError, match="match the window token count"):
        word_probabilities([window], [[one_hot("O")]], word_count=1)
    with pytest.raises(EvaluationError, match="unknown word index"):
        word_probabilities([window], [[one_hot("O")] * 2], word_count=0)


def test_extract_spans_groups_bio_and_starts_new_span_after_a_gap() -> None:
    labels = ["B-COMPANY", "I-COMPANY", "O", "I-TOTAL", "B-TOTAL", "I-ADDRESS"]
    texts = ["ABC", "STORE", "x", "1.00", "1.00", "ROAD"]

    spans = extract_spans(labels, texts)

    assert [(s.field, s.word_start, s.word_end, s.text) for s in spans] == [
        ("company", 0, 2, "ABC STORE"),
        ("total", 3, 4, "1.00"),
        ("total", 4, 5, "1.00"),
        ("address", 5, 6, "ROAD"),
    ]
    with pytest.raises(EvaluationError, match="Unknown label"):
        extract_spans(["B-NOPE"], ["x"])


def test_select_value_prefers_repeated_strings_then_confidence() -> None:
    spans = [
        EntitySpan("total", 0, 1, "9.00", 0.6),
        EntitySpan("total", 5, 6, "9.00", 0.7),
        EntitySpan("total", 8, 9, "1.50", 0.99),
        EntitySpan("date", 2, 3, "25/12/2018", 0.5),
    ]

    chosen = select_value(spans, "total")

    assert chosen is not None and (chosen.text, chosen.score) == ("9.00", 0.7)
    assert select_value(spans, "address") is None
    with pytest.raises(EvaluationError, match="Unknown field"):
        select_value(spans, "tax")


# ----------------------------------------------------------------- metrics
def make_receipt(
    predicted: dict[str, str | None],
    gold: dict[str, str],
    *,
    recoverable: bool = True,
    spans: bool = True,
) -> ReceiptEvaluation:
    fields = ("company", "address", "date", "total")
    gold_spans = tuple(EntitySpan(f, i, i + 1, gold[f], 1.0) for i, f in enumerate(fields))
    predicted_spans = tuple(
        EntitySpan(f, i, i + 1, text, 1.0)
        for i, f in enumerate(fields)
        if (text := predicted.get(f)) is not None and spans
    )
    return ReceiptEvaluation(
        document_id="d",
        gold_spans=gold_spans,
        predicted_spans=predicted_spans,
        gold_values=gold,
        predicted_values={
            f: (EntitySpan(f, i, i + 1, predicted[f], 1.0) if predicted.get(f) else None)
            for i, f in enumerate(fields)
        },
        recoverable=dict.fromkeys(fields, recoverable),
    )


GOLD = {"company": "ABC SDN BHD", "address": "1 Main St, KL", "date": "25/12/2018", "total": "9.00"}


def test_exact_match_ignores_punctuation_and_case_and_counts_recoverable() -> None:
    perfect = make_receipt(
        {
            "company": "abc sdn bhd",
            "address": "1 main st kl",
            "date": "25-12-2018",
            "total": "9.00",
        },
        GOLD,
    )
    half = make_receipt({"company": "ABC SDN BHD", "total": "1.00"}, GOLD, recoverable=False)

    metrics = field_exact_match_metrics([perfect, half])

    assert metrics["company"]["correct"] == 2 and metrics["company"]["f1"] == 1.0
    assert metrics["total"]["correct"] == 1 and metrics["total"]["predicted"] == 2
    assert metrics["total"]["precision"] == 0.5 and metrics["total"]["recall"] == 0.5
    assert metrics["address"]["predicted"] == 1 and metrics["address"]["recall"] == 0.5
    assert metrics["company"]["recoverable_ratio"] == 0.5
    assert metrics["company"]["recall_of_recoverable"] == 1.0
    assert metrics["micro"]["gold"] == 8


def test_span_metrics_need_exact_word_boundaries() -> None:
    right = make_receipt(GOLD, GOLD)
    shifted = EntitySpan("total", 3, 5, "9.00 RM", 1.0)
    kept = tuple(span for span in right.predicted_spans if span.field != "total")
    wrong = _with_spans(right, (*kept, shifted))

    metrics = span_metrics([right, wrong])

    assert metrics["total"]["correct"] == 1 and metrics["total"]["predicted"] == 2
    assert metrics["company"]["f1"] == 1.0
    assert 0 < metrics["micro"]["f1"] < 1


def _with_spans(receipt: ReceiptEvaluation, spans: tuple[EntitySpan, ...]) -> ReceiptEvaluation:
    return ReceiptEvaluation(
        document_id=receipt.document_id,
        gold_spans=receipt.gold_spans,
        predicted_spans=spans,
        gold_values=receipt.gold_values,
        predicted_values=receipt.predicted_values,
        recoverable=receipt.recoverable,
    )


def test_evaluate_names_the_primary_metric_and_rejects_empty_input() -> None:
    report = evaluate_receipts([make_receipt(GOLD, GOLD)])

    assert report["primary_metric"] == {"name": "field_exact_match_f1", "value": 1.0}
    assert report["receipt_count"] == 1
    with pytest.raises(EvaluationError, match="no receipts"):
        evaluate_receipts([])


# ------------------------------------------------------------------ runner
def make_config(tmp_path: Path) -> dict[str, Any]:
    config = yaml.safe_load(Path("configs/base.yaml").read_text(encoding="utf-8"))
    config["data"]["raw_root"] = str(tmp_path / "raw")
    config["data"]["processed_root"] = str(tmp_path / "processed")
    config["data"]["excluded_records"] = []
    config["data"].pop("ocr_source")
    config["preparation"]["split"]["validation_ratio"] = 0.5
    return config


def make_raw(key: str) -> dict[str, Any]:
    return {
        "image": object(),
        "key": key,
        "image_size": {"width": 100, "height": 200},
        "entities": {
            "company": "Store",
            "address": "Road",
            "date": "2026-09-08",
            "total": "1.00",
        },
        "words": ["Store", "Road", "2026-09-08", "1.00"],
        "bboxes": [[0, 0, 20, 10], [0, 20, 20, 30], [0, 40, 50, 50], [0, 60, 20, 70]],
    }


def gold_window_encoder(prepared: Any, split: str, processor: Any, settings: Any, dataset: Any):
    windows = []
    for record in prepared.records_for(split):
        size = len(record.words)
        windows.append(
            make_window(
                tuple(range(size)),
                tuple(LABEL2ID[label] for label in record.bio_labels),
                record.document_id,
            )
        )
    return windows


def run(tmp_path: Path, predictor_factory: Any, **kwargs: Any):
    config = make_config(tmp_path)
    dataset = {
        "train": [make_raw(f"train-{i}") for i in range(4)],
        "test": [make_raw("test-1")],
    }
    return run_evaluation(
        config,
        tmp_path / "checkpoint-9",
        output_dir=tmp_path / "artifacts" / "evaluation" / kwargs.pop("name", "out"),
        dataset_loader=lambda repository, revision, cache: dataset,
        processor_loader=lambda settings: object(),
        predictor_loader=predictor_factory,
        window_encoder=gold_window_encoder,
        **kwargs,
    ), config


def gold_predictor(tmp_path: Path):
    """Predict each receipt's own gold labels, looked up from the prepared records."""

    def factory(checkpoint: Path, processor: Any):
        labels = ["B-COMPANY", "B-ADDRESS", "B-DATE", "B-TOTAL"]

        def predict(windows):
            return [[one_hot(label) for label in labels] for _ in windows]

        return predict

    return factory


def test_run_evaluation_scores_a_perfect_model_and_writes_the_report(tmp_path: Path) -> None:
    (tmp_path / "checkpoint-9").mkdir()

    result, _ = run(tmp_path, gold_predictor(tmp_path), verify_provenance=False)

    report = result.report
    assert report["primary_metric"] == {"name": "field_exact_match_f1", "value": 1.0}
    assert report["split"] == "validation" and report["provenance"] == {"verified": False}
    assert report["span"]["micro"]["f1"] == 1.0
    written = json.loads((result.output_dir / "metrics.json").read_text(encoding="utf-8"))
    assert written == json.loads(json.dumps(report))
    lines = (result.output_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == report["receipt_count"]
    assert json.loads(lines[0])["predicted"]["total"]["text"] == "1.00"


def test_run_evaluation_scores_a_model_that_predicts_nothing(tmp_path: Path) -> None:
    (tmp_path / "checkpoint-9").mkdir()

    def silent(checkpoint: Path, processor: Any):
        return lambda windows: [[one_hot("O")] * len(w.input_ids) for w in windows]

    result, _ = run(tmp_path, silent, verify_provenance=False)

    assert result.report["primary_metric"]["value"] == 0.0
    assert result.report["field_exact_match"]["total"]["predicted"] == 0


def test_run_evaluation_verifies_checkpoint_provenance(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint-9"
    checkpoint.mkdir()
    first, config = run(tmp_path, gold_predictor(tmp_path), verify_provenance=False, name="a")
    model = LayoutLMv3Settings.from_config(config)
    metadata = {
        "dataset": {"preprocessing_fingerprint": first.report["fingerprint"]},
        "model": {
            "model_id": model.model_id,
            "model_revision": model.model_revision,
            "num_labels": NUM_LABELS,
        },
        "git": {"commit_sha": "x", "dirty": False},
    }
    (checkpoint / "run_metadata.json").write_text(json.dumps(metadata), encoding="utf-8")

    verified, _ = run(tmp_path, gold_predictor(tmp_path), name="b")
    assert verified.report["provenance"]["verified"] is True

    wrong = deepcopy(metadata)
    wrong["dataset"]["preprocessing_fingerprint"] = "0" * 64
    (checkpoint / "run_metadata.json").write_text(json.dumps(wrong), encoding="utf-8")
    with pytest.raises(EvaluationError, match="different prepared data"):
        run(tmp_path, gold_predictor(tmp_path), name="c")

    wrong = deepcopy(metadata)
    wrong["model"]["model_revision"] = "other"
    (checkpoint / "run_metadata.json").write_text(json.dumps(wrong), encoding="utf-8")
    with pytest.raises(EvaluationError, match="model_revision"):
        run(tmp_path, gold_predictor(tmp_path), name="d")

    (checkpoint / "run_metadata.json").unlink()
    with pytest.raises(EvaluationError, match="missing run_metadata.json"):
        verify_checkpoint_provenance(checkpoint, fingerprint="a" * 64, model_settings=model)


def test_run_evaluation_refuses_bad_requests(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    with pytest.raises(EvaluationError, match="does not exist"):
        run_evaluation(config, tmp_path / "missing")
    (tmp_path / "checkpoint-9").mkdir()
    with pytest.raises(EvaluationError, match="split must be one of"):
        run_evaluation(config, tmp_path / "checkpoint-9", split="all")
    bad = deepcopy(config)
    bad["evaluation"]["primary_metric"] = "accuracy"
    with pytest.raises(EvaluationError, match="primary_metric"):
        run_evaluation(bad, tmp_path / "checkpoint-9")

    run(tmp_path, gold_predictor(tmp_path), verify_provenance=False, name="same")
    with pytest.raises(EvaluationError, match="already exists"):
        run(tmp_path, gold_predictor(tmp_path), verify_provenance=False, name="same")
