"""PaddleOCR adapter for high-accuracy invoice text and bounding box extraction."""

from __future__ import annotations

import logging
import re
from typing import Any

import numpy as np
from PIL import Image

from invoice_ai.inference.errors import OcrEngineError
from invoice_ai.inference.ocr.base import Box, OcrResult
from invoice_ai.inference.ocr.reading_order import sort_ocr_result

LOGGER = logging.getLogger(__name__)
_LEXICAL_WORD_PATTERN = re.compile(r"\S+")


class PaddleOcrEngine:
    """OCR engine adapter wrapping PaddleOCR (PP-OCR)."""

    def __init__(
        self,
        *,
        lang: str = "en",
        use_angle_cls: bool = True,
        min_confidence: float = 0.0,
        use_gpu: bool | None = None,
        paddle_ocr_instance: Any | None = None,
        sort_reading_order_enabled: bool = True,
        line_threshold: float = 0.5,
        split_words: bool = True,
    ) -> None:
        self.lang = lang
        self.use_angle_cls = use_angle_cls
        self.min_confidence = min_confidence
        self.use_gpu = use_gpu
        self.sort_reading_order_enabled = sort_reading_order_enabled
        self.line_threshold = line_threshold
        self.split_words = split_words

        if paddle_ocr_instance is not None:
            self._ocr = paddle_ocr_instance
        else:
            self._ocr = self._create_paddle_ocr(use_gpu=self.use_gpu)

    def _create_paddle_ocr(
        self,
        *,
        use_gpu: bool | None = None,
        enable_mkldnn: bool | None = None,
    ) -> Any:
        try:
            from paddleocr import PaddleOCR
        except ImportError as error:
            raise OcrEngineError(
                "paddleocr is required to use PaddleOcrEngine. "
                "Install it with 'pip install paddlepaddle paddleocr'."
            ) from error

        init_kwargs: dict[str, Any] = {
            "lang": self.lang,
        }
        if self.use_angle_cls:
            init_kwargs["use_angle_cls"] = True
        if use_gpu is not None:
            init_kwargs["use_gpu"] = use_gpu
        if enable_mkldnn is not None:
            init_kwargs["enable_mkldnn"] = enable_mkldnn

        try:
            return PaddleOCR(**init_kwargs, show_log=False)
        except (TypeError, ValueError, Exception):
            return PaddleOCR(**init_kwargs)

    def extract(self, image: Image.Image) -> OcrResult:
        """Extract lexical words and bounding boxes using PaddleOCR."""
        if not isinstance(image, Image.Image):
            raise OcrEngineError(f"image must be a PIL.Image.Image; got {type(image)}.")

        img_rgb = image.convert("RGB")
        img_array = np.array(img_rgb)

        try:
            raw_output = self._ocr.ocr(img_array, cls=self.use_angle_cls)
        except Exception as error:
            err_str = str(error).lower()
            if "cudnn" in err_str or "cuda" in err_str or "gpu" in err_str:
                LOGGER.warning(
                    "PaddleOCR GPU execution encountered hardware error (%s); falling back to CPU.",
                    error,
                )
                try:
                    self._ocr = self._create_paddle_ocr(use_gpu=False)
                    raw_output = self._ocr.ocr(img_array, cls=self.use_angle_cls)
                except Exception as cpu_error:
                    if any(
                        token in str(cpu_error).lower()
                        for token in ("primitive", "mkldnn", "onednn")
                    ):
                        LOGGER.warning(
                            "PaddleOCR CPU hit oneDNN error (%s); retrying without MKLDNN.",
                            cpu_error,
                        )
                        try:
                            self._ocr = self._create_paddle_ocr(
                                use_gpu=False,
                                enable_mkldnn=False,
                            )
                            raw_output = self._ocr.ocr(img_array, cls=self.use_angle_cls)
                        except Exception as no_mkldnn_error:
                            raise OcrEngineError(
                                f"PaddleOCR extraction failed: {error} "
                                f"(CPU fallback failed: {no_mkldnn_error})."
                            ) from no_mkldnn_error
                    else:
                        raise OcrEngineError(
                            f"PaddleOCR extraction failed: {error} "
                            f"(CPU fallback failed: {cpu_error})."
                        ) from cpu_error
            elif any(token in err_str for token in ("primitive", "mkldnn", "onednn")):
                LOGGER.warning(
                    "PaddleOCR hit oneDNN error (%s); retrying on CPU with MKLDNN disabled.",
                    error,
                )
                try:
                    self._ocr = self._create_paddle_ocr(use_gpu=False, enable_mkldnn=False)
                    raw_output = self._ocr.ocr(img_array, cls=self.use_angle_cls)
                except Exception as no_mkldnn_error:
                    raise OcrEngineError(
                        f"PaddleOCR extraction failed: {error} "
                        f"(MKLDNN-disabled fallback failed: {no_mkldnn_error})."
                    ) from no_mkldnn_error
            else:
                raise OcrEngineError(f"PaddleOCR extraction failed: {error}.") from error

        words, boxes = self._parse_paddle_output(raw_output, image_size=image.size)
        result = OcrResult(words=words, boxes=boxes)

        if self.sort_reading_order_enabled:
            return sort_ocr_result(result, line_threshold=self.line_threshold)
        return result

    def _parse_paddle_output(
        self,
        raw_output: Any,
        image_size: tuple[int, int],
    ) -> tuple[tuple[str, ...], tuple[Box, ...]]:
        img_w, img_h = image_size
        if not raw_output or raw_output[0] is None:
            return (), ()

        # PaddleOCR returns a list of results per image (page)
        lines = raw_output[0] if isinstance(raw_output, list) else raw_output
        if not isinstance(lines, list):
            return (), ()

        words: list[str] = []
        boxes: list[Box] = []

        for line_item in lines:
            if not isinstance(line_item, (list, tuple)) or len(line_item) < 2:
                continue

            polygon, rec_res = line_item[0], line_item[1]
            if not isinstance(rec_res, (list, tuple)) or len(rec_res) < 2:
                continue

            text, conf = str(rec_res[0]).strip(), float(rec_res[1])
            if not text or conf < self.min_confidence:
                continue

            # Convert polygon (e.g. [[x1, y1], [x2, y2], [x3, y3], [x4, y4]]) to axis-aligned box
            try:
                xs = [pt[0] for pt in polygon]
                ys = [pt[1] for pt in polygon]
                x0 = max(0, min(img_w, int(round(min(xs)))))
                y0 = max(0, min(img_h, int(round(min(ys)))))
                x1 = max(0, min(img_w, int(round(max(xs)))))
                y1 = max(0, min(img_h, int(round(max(ys)))))
            except (ValueError, TypeError, IndexError):
                continue

            if x1 <= x0:
                x1 = min(img_w, x0 + 1)
            if y1 <= y0:
                y1 = min(img_h, y0 + 1)

            region_box = (x0, y0, x1, y1)

            if self.split_words:
                matches = list(_LEXICAL_WORD_PATTERN.finditer(text))
                if not matches:
                    continue
                text_len = len(text)
                width = x1 - x0
                for match in matches:
                    start, end = match.span()
                    w_x0 = x0 + (width * start) // text_len
                    w_x1 = x0 + (width * end) // text_len
                    if w_x1 <= w_x0:
                        w_x1 = min(img_w, w_x0 + 1)
                    words.append(match.group())
                    boxes.append((w_x0, y0, w_x1, y1))
            else:
                words.append(text)
                boxes.append(region_box)

        return tuple(words), tuple(boxes)

