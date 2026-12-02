"""Offline unit tests for the HTTP inference server."""

from __future__ import annotations

import base64
import io
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

from PIL import Image

from invoice_ai.evaluation.decoding import EntitySpan
from invoice_ai.inference.ocr.base import OcrResult
from invoice_ai.inference.pipeline import InferenceResult
from invoice_ai.inference.server import create_server, serialize_inference_result


class _FakePredictor:
    def __init__(self, result: InferenceResult) -> None:
        self._result = result

    def predict(self, image: Image.Image) -> InferenceResult:
        return self._result


def _make_sample_png_base64(width: int = 200, height: int = 100) -> str:
    img = Image.new("RGB", (width, height), color=(255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _sample_result() -> InferenceResult:
    ocr = OcrResult(
        words=("ACME", "CORP", "TOTAL", "42.00"),
        boxes=((20, 10, 60, 20), (70, 10, 110, 20), (20, 50, 80, 60), (120, 50, 180, 60)),
    )
    spans = [
        EntitySpan(field="company", word_start=0, word_end=2, text="ACME CORP", score=0.95),
        EntitySpan(field="total", word_start=3, word_end=4, text="42.00", score=0.88),
    ]
    return InferenceResult(
        entities={"company": "ACME CORP", "address": None, "date": None, "total": "42.00"},
        confidence={"company": 0.95, "address": None, "date": None, "total": 0.88},
        spans=spans,
        ocr_word_count=4,
        ocr_result=ocr,
    )


def test_serialize_inference_result_normalizes_boxes_and_spans() -> None:
    payload = serialize_inference_result(
        _sample_result(),
        image_size=(200, 100),
        ocr_engine="paddle",
        device="cpu",
    )

    assert payload["mode"] == "live"
    assert payload["ocr_engine"] == "paddle"
    assert payload["device"] == "cpu"
    assert payload["ocr_word_count"] == 4
    assert payload["words"][0] == {"index": 0, "text": "ACME", "box": [0.1, 0.1, 0.3, 0.2]}
    assert payload["spans"][0] == {
        "field": "company",
        "text": "ACME CORP",
        "score": 0.95,
        "word_indices": [0, 1],
    }
    assert payload["spans"][1]["word_indices"] == [3]


def test_inference_server_health_and_extract(tmp_path: Path) -> None:
    fake_predictor = _FakePredictor(_sample_result())
    server = create_server(
        host="127.0.0.1",
        port=0,
        model_dir=tmp_path,
        predictor_factory=lambda _dir, _ocr, _dev: fake_predictor,  # type: ignore[return-value]
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health") as resp:
            assert resp.status == 200
            health = json.loads(resp.read().decode("utf-8"))
            assert health["status"] == "ok"
            assert health["model_exists"] is True

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/extract",
            data=json.dumps(
                {
                    "image_base64": _make_sample_png_base64(200, 100),
                    "ocr_engine": "mock",
                    "device": "cpu",
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            assert resp.status == 200
            body = json.loads(resp.read().decode("utf-8"))
            assert body["mode"] == "live"
            assert body["entities"]["company"] == "ACME CORP"
            assert body["entities"]["total"] == "42.00"
            assert len(body["words"]) == 4

        bad_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/extract",
            data=json.dumps({"image_base64": "abc", "ocr_engine": "invalid"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            urllib.request.urlopen(bad_req)
            raise AssertionError("Expected HTTPError for invalid ocr_engine")
        except urllib.error.HTTPError as err:
            assert err.code == 400
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_inference_server_returns_503_when_model_missing(tmp_path: Path) -> None:
    def _missing_factory(model_dir: Path, _ocr: str, _dev: str) -> object:
        raise FileNotFoundError(f"Missing {model_dir}")

    server = create_server(
        host="127.0.0.1",
        port=0,
        model_dir=tmp_path / "missing",
        predictor_factory=_missing_factory,  # type: ignore[arg-type]
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/extract",
            data=json.dumps(
                {
                    "image_base64": _make_sample_png_base64(),
                    "ocr_engine": "mock",
                    "device": "cpu",
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            urllib.request.urlopen(req)
            raise AssertionError("Expected HTTPError 503")
        except urllib.error.HTTPError as err:
            assert err.code == 503
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

