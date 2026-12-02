"""Lightweight HTTP inference server for the InvoiceAI frontend."""

from __future__ import annotations

import base64
import binascii
import io
import json
import logging
import os
import threading
from collections.abc import Callable
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

from invoice_ai.inference.errors import InferenceError, InferenceValidationError
from invoice_ai.inference.pipeline import InferenceResult, InvoicePredictor, load_predictor

LOGGER = logging.getLogger(__name__)

DEFAULT_MODEL_DIR = Path(os.environ.get("INVOICEAI_MODEL_PATH", "artifacts/exported/baseline-t4"))
ALLOWED_OCR_ENGINES = ("paddle", "tesseract", "mock")
ALLOWED_DEVICES = ("cpu", "cuda")
MAX_REQUEST_BYTES = 15 * 1024 * 1024  # ~10 MB image after base64 overhead

PredictorFactory = Callable[[Path, str, str], InvoicePredictor]


def serialize_inference_result(
    result: InferenceResult,
    *,
    image_size: tuple[int, int],
    ocr_engine: str,
    device: str,
    mode: str = "live",
) -> dict[str, Any]:
    """Convert an ``InferenceResult`` to the JSON contract expected by the frontend."""

    width, height = image_size
    if width <= 0 or height <= 0:
        raise InferenceValidationError(f"Image dimensions must be positive; got {image_size}.")

    words = [
        {
            "index": index,
            "text": text,
            "box": [
                round(box[0] / width, 6),
                round(box[1] / height, 6),
                round(box[2] / width, 6),
                round(box[3] / height, 6),
            ],
        }
        for index, (text, box) in enumerate(zip(result.words, result.boxes, strict=True))
    ]

    spans = [
        {
            "field": span.field,
            "text": span.text,
            "score": round(span.score, 6),
            "word_indices": list(range(span.word_start, span.word_end)),
        }
        for span in result.spans
    ]

    return {
        "mode": mode,
        "ocr_engine": ocr_engine,
        "device": device,
        "entities": dict(result.entities),
        "confidence": dict(result.confidence),
        "spans": spans,
        "words": words,
        "ocr_word_count": result.ocr_word_count,
    }


def _default_predictor_factory(model_dir: Path, ocr_engine: str, device: str) -> InvoicePredictor:
    if not model_dir.exists():
        raise FileNotFoundError(
            f"Exported model directory '{model_dir}' does not exist."
        )
    return load_predictor(model_dir, ocr_engine_name=ocr_engine, device=device)


class PredictorRegistry:
    """Thread-safe cache of ``InvoicePredictor`` instances keyed by (ocr_engine, device)."""

    def __init__(
        self,
        model_dir: Path = DEFAULT_MODEL_DIR,
        *,
        predictor_factory: PredictorFactory | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self._factory = predictor_factory or _default_predictor_factory
        self._cache: dict[tuple[str, str], InvoicePredictor] = {}
        self._lock = threading.Lock()

    def get(self, ocr_engine: str, device: str) -> InvoicePredictor:
        key = (ocr_engine.lower(), device.lower())
        with self._lock:
            if key not in self._cache:
                LOGGER.info(
                    "Loading predictor model=%s ocr_engine=%s device=%s",
                    self.model_dir,
                    key[0],
                    key[1],
                )
                self._cache[key] = self._factory(self.model_dir, key[0], key[1])
            return self._cache[key]


def create_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    *,
    model_dir: Path = DEFAULT_MODEL_DIR,
    predictor_factory: PredictorFactory | None = None,
) -> ThreadingHTTPServer:
    """Create a configured ``ThreadingHTTPServer`` for invoice extraction."""

    registry = PredictorRegistry(model_dir, predictor_factory=predictor_factory)

    class InferenceHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            LOGGER.info("%s - %s", self.address_string(), format % args)

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self) -> None:
            self.send_response(HTTPStatus.NO_CONTENT)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            if self.path.rstrip("/") == "/health":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "model_dir": str(registry.model_dir),
                        "model_exists": registry.model_dir.exists(),
                    },
                )
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found."})

        def do_POST(self) -> None:
            if self.path.rstrip("/") != "/extract":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found."})
                return

            try:
                content_length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length header."})
                return

            if content_length <= 0:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Request body is required."})
                return
            if content_length > MAX_REQUEST_BYTES:
                self._send_json(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    {"error": "Request payload exceeds size limit."},
                )
                return

            raw_body = self.rfile.read(content_length)
            try:
                payload = json.loads(raw_body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body."})
                return

            if not isinstance(payload, dict):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "JSON body must be an object."})
                return

            ocr_engine = str(payload.get("ocr_engine", "paddle")).lower()
            device = str(payload.get("device", "cpu")).lower()
            if ocr_engine not in ALLOWED_OCR_ENGINES:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": f"Unsupported ocr_engine '{ocr_engine}'."},
                )
                return
            if device not in ALLOWED_DEVICES:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": f"Unsupported device '{device}'."},
                )
                return

            image_b64 = payload.get("image_base64")
            if not isinstance(image_b64, str) or not image_b64.strip():
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "Missing 'image_base64' field."},
                )
                return

            try:
                if "," in image_b64 and image_b64.startswith("data:"):
                    image_b64 = image_b64.split(",", 1)[1]
                image_bytes = base64.b64decode(image_b64, validate=True)
                image = Image.open(io.BytesIO(image_bytes))
                image.load()
            except (binascii.Error, UnidentifiedImageError, OSError) as error:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": f"Invalid image data: {error}"},
                )
                return

            try:
                predictor = registry.get(ocr_engine, device)
                result = predictor.predict(image)
                response_payload = serialize_inference_result(
                    result,
                    image_size=image.size,
                    ocr_engine=ocr_engine,
                    device=device,
                    mode="live",
                )
                self._send_json(HTTPStatus.OK, response_payload)
            except FileNotFoundError as error:
                LOGGER.warning("Model artifact not found: %s", error)
                self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": str(error)})
            except InferenceError as error:
                LOGGER.exception("Inference failed: %s", error)
                self._send_json(HTTPStatus.UNPROCESSABLE_ENTITY, {"error": str(error)})
            except Exception as error:
                LOGGER.exception("Unexpected error during inference: %s", error)
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(error)})

    return ThreadingHTTPServer((host, port), InferenceHandler)


def serve(
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    model_dir: Path = DEFAULT_MODEL_DIR,
) -> None:
    """Start the blocking inference HTTP server."""

    server = create_server(host=host, port=port, model_dir=model_dir)
    LOGGER.info("InvoiceAI inference server listening on http://%s:%s", host, port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        LOGGER.info("Shutting down InvoiceAI inference server.")
    finally:
        server.server_close()

