"""Unit tests for inference OCR adapter and reading order sorting."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from PIL import Image

from invoice_ai.evaluation.decoding import EntitySpan
from invoice_ai.inference.encoding import (
    InferenceEncodingSettings,
    encode_unannotated_image,
)
from invoice_ai.inference.errors import (
    InferenceValidationError,
    OcrEngineError,
)
from invoice_ai.inference.ocr.base import OcrEngine, OcrResult
from invoice_ai.inference.ocr.factory import get_ocr_engine
from invoice_ai.inference.ocr.mock import (
    DEFAULT_MOCK_BOXES,
    DEFAULT_MOCK_WORDS,
    MockOcrEngine,
)
from invoice_ai.inference.ocr.paddle import PaddleOcrEngine
from invoice_ai.inference.ocr.reading_order import sort_ocr_result, sort_reading_order
from invoice_ai.inference.ocr.tesseract import TesseractOcrEngine
from invoice_ai.inference.pipeline import (
    InferenceResult,
    InvoicePredictor,
    load_predictor,
)
from invoice_ai.inference.visualization import FIELD_COLORS, visualize_prediction
from invoice_ai.modeling.labels import LABEL2ID, LABELS
from invoice_ai.modeling.processor import IGNORE_INDEX


class TestOcrResult:
    """Tests for OcrResult dataclass validation and serialization."""

    def test_valid_ocr_result(self) -> None:
        words = ("INVOICE", "TOTAL", "100.00")
        boxes = ((10, 20, 50, 40), (60, 20, 100, 40), (110, 20, 150, 40))
        result = OcrResult(words=words, boxes=boxes)

        assert len(result) == 3
        assert result.words == words
        assert result.boxes == boxes
        assert result.to_dict() == {
            "words": ["INVOICE", "TOTAL", "100.00"],
            "boxes": [[10, 20, 50, 40], [60, 20, 100, 40], [110, 20, 150, 40]],
        }

    def test_empty_ocr_result(self) -> None:
        result = OcrResult(words=(), boxes=())
        assert len(result) == 0
        assert result.words == ()
        assert result.boxes == ()
        assert result.to_dict() == {"words": [], "boxes": []}

    def test_mismatched_lengths_raise_error(self) -> None:
        with pytest.raises(InferenceValidationError, match="equal lengths"):
            OcrResult(words=("ONE", "TWO"), boxes=((0, 0, 10, 10),))

    def test_empty_word_string_raises_error(self) -> None:
        with pytest.raises(InferenceValidationError, match="non-empty string"):
            OcrResult(words=("VALID", "   "), boxes=((0, 0, 10, 10), (10, 0, 20, 10)))

    def test_invalid_box_coordinates_raise_error(self) -> None:
        # Negative coordinate
        with pytest.raises(InferenceValidationError, match="non-negative"):
            OcrResult(words=("TEST",), boxes=((-1, 0, 10, 10),))

        # x0 > x1
        with pytest.raises(InferenceValidationError, match="ordered coordinates"):
            OcrResult(words=("TEST",), boxes=((20, 0, 10, 10),))

        # y0 > y1
        with pytest.raises(InferenceValidationError, match="ordered coordinates"):
            OcrResult(words=("TEST",), boxes=((0, 20, 10, 10),))

        # Non-integer coordinate
        with pytest.raises(InferenceValidationError, match="must be integers"):
            OcrResult(words=("TEST",), boxes=((0, "invalid", 10, 10),))  # type: ignore[arg-type]

        # Wrong box length
        with pytest.raises(InferenceValidationError, match="four coordinates"):
            OcrResult(words=("TEST",), boxes=((0, 0, 10),))  # type: ignore[arg-type]


class TestReadingOrder:
    """Tests for reading order sorting with line clustering."""

    def test_empty_and_single_word(self) -> None:
        words, boxes = sort_reading_order([], [])
        assert words == ()
        assert boxes == ()

        words, boxes = sort_reading_order(["HELLO"], [(10, 20, 50, 40)])
        assert words == ("HELLO",)
        assert boxes == ((10, 20, 50, 40),)

    def test_reading_order_sorting_basic(self) -> None:
        # Two lines: Line 1 (y: 20-40), Line 2 (y: 60-80)
        # Line 1: "TAX" (x: 10-40), "INVOICE" (x: 50-100)
        # Line 2: "DATE:" (x: 10-50), "2024-01-01" (x: 60-120)
        # Provided in reversed order
        input_words = ["2024-01-01", "INVOICE", "DATE:", "TAX"]
        input_boxes = [
            (60, 60, 120, 80),
            (50, 20, 100, 40),
            (10, 60, 50, 80),
            (10, 20, 40, 40),
        ]

        sorted_words, sorted_boxes = sort_reading_order(input_words, input_boxes)
        assert sorted_words == ("TAX", "INVOICE", "DATE:", "2024-01-01")
        assert sorted_boxes == (
            (10, 20, 40, 40),
            (50, 20, 100, 40),
            (10, 60, 50, 80),
            (60, 60, 120, 80),
        )

    def test_reading_order_sorting_with_vertical_jitter(self) -> None:
        # On the same text line:
        # "TOTAL" at x=10, y=102..122 (slightly lower due to scan/jitter)
        # "$50.00" at x=200, y=100..120 (slightly higher)
        # Without line clustering, $50.00 would mistakenly sort ahead of TOTAL!
        input_words = ["$50.00", "TOTAL"]
        input_boxes = [
            (200, 100, 260, 120),
            (10, 102, 70, 122),
        ]

        sorted_words, sorted_boxes = sort_reading_order(input_words, input_boxes)
        assert sorted_words == ("TOTAL", "$50.00")
        assert sorted_boxes == (
            (10, 102, 70, 122),
            (200, 100, 260, 120),
        )

    def test_sort_ocr_result_wrapper(self) -> None:
        result = OcrResult(
            words=("WORLD", "HELLO"),
            boxes=((100, 10, 150, 30), (10, 10, 60, 30)),
        )
        sorted_result = sort_ocr_result(result)
        assert sorted_result.words == ("HELLO", "WORLD")
        assert sorted_result.boxes == ((10, 10, 60, 30), (100, 10, 150, 30))

    def test_pure_geometric_sorting(self) -> None:
        input_words = ["SECOND", "FIRST"]
        input_boxes = [(10, 50, 50, 70), (10, 20, 50, 40)]
        sorted_words, _ = sort_reading_order(
            input_words, input_boxes, use_line_clustering=False
        )
        assert sorted_words == ("FIRST", "SECOND")

    def test_reading_order_validation_errors(self) -> None:
        with pytest.raises(InferenceValidationError, match="equal lengths"):
            sort_reading_order(["A", "B"], [(0, 0, 10, 10)])

        with pytest.raises(InferenceValidationError, match="non-empty string"):
            sort_reading_order(["   "], [(0, 0, 10, 10)])

        with pytest.raises(InferenceValidationError, match="4 coordinates"):
            sort_reading_order(["A"], [(0, 0, 10)])  # type: ignore[arg-type]


class TestMockOcrEngine:
    """Tests for MockOcrEngine."""

    def test_mock_ocr_engine_protocol_conformance(self) -> None:
        engine = MockOcrEngine()
        assert isinstance(engine, OcrEngine)

    def test_mock_ocr_engine_default_output(self) -> None:
        engine = MockOcrEngine()
        image = Image.new("RGB", (300, 400), color="white")
        result = engine.extract(image)

        assert isinstance(result, OcrResult)
        assert result.words == DEFAULT_MOCK_WORDS
        assert result.boxes == DEFAULT_MOCK_BOXES

    def test_mock_ocr_engine_custom_words_and_boxes(self) -> None:
        words = ("STORE", "RECEIPT")
        boxes = ((10, 10, 60, 30), (70, 10, 130, 30))
        engine = MockOcrEngine(words=words, boxes=boxes)

        image = Image.new("RGB", (200, 200), color="white")
        result = engine.extract(image)
        assert result.words == words
        assert result.boxes == boxes

    def test_mock_ocr_engine_per_image_size(self) -> None:
        res_small = OcrResult(words=("SMALL",), boxes=((5, 5, 25, 25),))
        res_large = OcrResult(words=("LARGE",), boxes=((10, 10, 50, 50),))

        engine = MockOcrEngine(
            results_by_image_size={
                (100, 100): res_small,
                (500, 500): res_large,
            }
        )

        img_small = Image.new("RGB", (100, 100))
        img_large = Image.new("RGB", (500, 500))
        img_other = Image.new("RGB", (200, 200))

        assert engine.extract(img_small).words == ("SMALL",)
        assert engine.extract(img_large).words == ("LARGE",)
        assert engine.extract(img_other).words == DEFAULT_MOCK_WORDS

    def test_mock_ocr_engine_invalid_inputs(self) -> None:
        engine = MockOcrEngine()
        with pytest.raises(OcrEngineError, match="must be a PIL.Image.Image"):
            engine.extract("not_an_image")  # type: ignore[arg-type]

        with pytest.raises(InferenceValidationError, match="Both words and boxes"):
            MockOcrEngine(words=("A",))  # type: ignore[arg-type]


class TestTesseractOcrEngine:
    """Tests for TesseractOcrEngine."""

    def test_tesseract_engine_protocol_conformance(self) -> None:
        mock_pytesseract = MagicMock()
        engine = TesseractOcrEngine(pytesseract_module=mock_pytesseract)
        assert isinstance(engine, OcrEngine)

    def test_tesseract_missing_dependency_raises_error(self) -> None:
        with pytest.raises(OcrEngineError, match="pytesseract is required"):
            TesseractOcrEngine(pytesseract_module=None)

    def test_tesseract_extraction_success(self) -> None:
        mock_pytesseract = MagicMock()
        mock_pytesseract.Output.DICT = "dict"
        mock_pytesseract.image_to_data.return_value = {
            "text": ["", "  ", "COFFEE", "SHOP", "10.50"],
            "left": [0, 10, 20, 80, 20],
            "top": [0, 0, 30, 30, 80],
            "width": [0, 5, 50, 40, 50],
            "height": [0, 5, 20, 20, 20],
            "conf": [-1, -1, 95.0, 92.0, 88.0],
        }

        engine = TesseractOcrEngine(
            pytesseract_module=mock_pytesseract,
            min_confidence=50.0,
        )

        image = Image.new("RGB", (300, 200), color="white")
        result = engine.extract(image)

        assert isinstance(result, OcrResult)
        assert result.words == ("COFFEE", "SHOP", "10.50")
        assert result.boxes == (
            (20, 30, 70, 50),
            (80, 30, 120, 50),
            (20, 80, 70, 100),
        )

    def test_tesseract_extraction_clamps_coordinates(self) -> None:
        mock_pytesseract = MagicMock()
        mock_pytesseract.Output.DICT = "dict"
        mock_pytesseract.image_to_data.return_value = {
            "text": ["OVERFLOW"],
            "left": [90],
            "top": [90],
            "width": [50],
            "height": [50],
            "conf": [99.0],
        }

        engine = TesseractOcrEngine(pytesseract_module=mock_pytesseract)
        image = Image.new("RGB", (100, 100), color="white")
        result = engine.extract(image)

        assert result.words == ("OVERFLOW",)
        assert result.boxes == ((90, 90, 100, 100),)

    def test_tesseract_extraction_handles_failure(self) -> None:
        mock_pytesseract = MagicMock()
        mock_pytesseract.image_to_data.side_effect = RuntimeError("Tesseract binary crashed")

        engine = TesseractOcrEngine(pytesseract_module=mock_pytesseract)
        image = Image.new("RGB", (100, 100), color="white")

        with pytest.raises(OcrEngineError, match="Tesseract OCR extraction failed"):
            engine.extract(image)

    def test_tesseract_invalid_image_type(self) -> None:
        mock_pytesseract = MagicMock()
        engine = TesseractOcrEngine(pytesseract_module=mock_pytesseract)
        with pytest.raises(OcrEngineError, match="must be a PIL.Image.Image"):
            engine.extract("not_an_image")  # type: ignore[arg-type]


class TestPaddleOcrEngine:
    """Tests for PaddleOcrEngine."""

    def test_paddle_engine_protocol_conformance(self) -> None:
        mock_paddle = MagicMock()
        engine = PaddleOcrEngine(paddle_ocr_instance=mock_paddle)
        assert isinstance(engine, OcrEngine)

    def test_paddle_missing_dependency_raises_error(self) -> None:
        with pytest.raises(OcrEngineError, match="paddleocr is required"):
            PaddleOcrEngine(paddle_ocr_instance=None)

    def test_paddle_extraction_success_with_word_splitting(self) -> None:
        mock_paddle = MagicMock()
        # Mock PaddleOCR output: [[ [polygon, (text, conf)], ... ]]
        mock_paddle.ocr.return_value = [
            [
                [
                    [[10, 20], [110, 20], [110, 40], [10, 40]],
                    ("TAX INVOICE", 0.98),
                ],
                [
                    [[10, 60], [80, 60], [80, 80], [10, 80]],
                    ("$150.00", 0.95),
                ],
            ]
        ]

        engine = PaddleOcrEngine(
            paddle_ocr_instance=mock_paddle,
            split_words=True,
        )
        image = Image.new("RGB", (200, 200), color="white")
        result = engine.extract(image)

        assert isinstance(result, OcrResult)
        assert result.words == ("TAX", "INVOICE", "$150.00")
        assert len(result.boxes) == 3
        # Check that words were split with sub-boxes
        assert result.boxes[0][1] == 20  # y0
        assert result.boxes[1][1] == 20  # y0
        assert result.boxes[2][1] == 60  # y0

    def test_paddle_extraction_without_word_splitting(self) -> None:
        mock_paddle = MagicMock()
        mock_paddle.ocr.return_value = [
            [
                [
                    [[10, 20], [110, 20], [110, 40], [10, 40]],
                    ("TAX INVOICE", 0.98),
                ]
            ]
        ]

        engine = PaddleOcrEngine(
            paddle_ocr_instance=mock_paddle,
            split_words=False,
        )
        image = Image.new("RGB", (200, 200), color="white")
        result = engine.extract(image)

        assert result.words == ("TAX INVOICE",)
        assert result.boxes == ((10, 20, 110, 40),)

    def test_paddle_empty_or_none_output(self) -> None:
        mock_paddle = MagicMock()
        mock_paddle.ocr.return_value = [None]

        engine = PaddleOcrEngine(paddle_ocr_instance=mock_paddle)
        image = Image.new("RGB", (100, 100), color="white")
        result = engine.extract(image)

        assert result.words == ()
        assert result.boxes == ()

    def test_paddle_low_confidence_filtering(self) -> None:
        mock_paddle = MagicMock()
        mock_paddle.ocr.return_value = [
            [
                [
                    [[10, 20], [50, 20], [50, 40], [10, 40]],
                    ("BLURRY", 0.30),
                ],
                [
                    [[10, 60], [50, 60], [50, 80], [10, 80]],
                    ("CLEAR", 0.95),
                ],
            ]
        ]

        engine = PaddleOcrEngine(
            paddle_ocr_instance=mock_paddle,
            min_confidence=0.50,
        )
        image = Image.new("RGB", (100, 100), color="white")
        result = engine.extract(image)

        assert result.words == ("CLEAR",)

    def test_paddle_handles_runtime_failure(self) -> None:
        mock_paddle = MagicMock()
        mock_paddle.ocr.side_effect = RuntimeError("GPU out of memory")

        engine = PaddleOcrEngine(paddle_ocr_instance=mock_paddle)
        image = Image.new("RGB", (100, 100), color="white")

        with pytest.raises(OcrEngineError, match="PaddleOCR extraction failed"):
            engine.extract(image)

    def test_paddle_invalid_image_type(self) -> None:
        mock_paddle = MagicMock()
        engine = PaddleOcrEngine(paddle_ocr_instance=mock_paddle)
        with pytest.raises(OcrEngineError, match="must be a PIL.Image.Image"):
            engine.extract("invalid_image")  # type: ignore[arg-type]


class TestOcrFactory:
    """Tests for get_ocr_engine factory."""

    def test_get_mock_ocr_engine(self) -> None:
        engine = get_ocr_engine("mock")
        assert isinstance(engine, MockOcrEngine)

    def test_get_tesseract_ocr_engine_with_injected_module(self) -> None:
        mock_pytesseract = MagicMock()
        engine = get_ocr_engine("tesseract", pytesseract_module=mock_pytesseract)
        assert isinstance(engine, TesseractOcrEngine)

    def test_get_paddle_ocr_engine_with_injected_instance(self) -> None:
        mock_paddle = MagicMock()
        engine1 = get_ocr_engine("paddle", paddle_ocr_instance=mock_paddle)
        engine2 = get_ocr_engine("paddleocr", paddle_ocr_instance=mock_paddle)
        assert isinstance(engine1, PaddleOcrEngine)
        assert isinstance(engine2, PaddleOcrEngine)

    def test_unsupported_engine_raises_error(self) -> None:
        with pytest.raises(OcrEngineError, match="Unsupported OCR engine: 'easyocr'"):
            get_ocr_engine("easyocr")


class FakeEncoding(dict[str, object]):
    def __init__(self, values: dict[str, object], word_ids: list[list[int | None]]) -> None:
        super().__init__(values)
        self._word_ids = word_ids

    def word_ids(self, batch_index: int) -> list[int | None]:
        return self._word_ids[batch_index]


class FakeProcessor:
    def __init__(self, encoding: FakeEncoding) -> None:
        self.encoding = encoding
        self.call: dict[str, object] | None = None

    def __call__(self, **kwargs: object) -> FakeEncoding:
        self.call = kwargs
        return self.encoding


class TestInferenceEncoding:
    """Tests for inference encoding and unannotated window generation."""

    def test_encode_unannotated_image_single_window(self) -> None:
        # 3 words: "TAX", "INVOICE", "100.00"
        image = Image.new("RGB", (200, 400), color="white")
        ocr_result = OcrResult(
            words=("TAX", "INVOICE", "100.00"),
            boxes=((10, 20, 50, 40), (60, 20, 120, 40), (10, 60, 80, 80)),
        )

        fake_encoding = FakeEncoding(
            {
                "input_ids": [[0, 101, 102, 103, 2]],
                "attention_mask": [[1, 1, 1, 1, 1]],
                "bbox": [
                    [
                        [0, 0, 0, 0],
                        [50, 50, 250, 100],
                        [300, 50, 600, 100],
                        [50, 150, 400, 200],
                        [0, 0, 0, 0],
                    ]
                ],
                "offset_mapping": [[[0, 0], [0, 3], [0, 7], [0, 6], [0, 0]]],
                "overflow_to_sample_mapping": [0],
                "pixel_values": ["fake_pixels"],
            },
            word_ids=[[None, 0, 1, 2, None]],
        )
        processor = FakeProcessor(fake_encoding)

        windows = encode_unannotated_image(
            processor=processor,
            image=image,
            ocr_result=ocr_result,
        )

        assert len(windows) == 1
        window = windows[0]
        assert window.input_ids == (0, 101, 102, 103, 2)
        assert window.attention_mask == (1, 1, 1, 1, 1)
        # Dummy first-subword labels: 0 for first subword, IGNORE_INDEX for special/non-word
        assert window.labels == (IGNORE_INDEX, 0, 0, 0, IGNORE_INDEX)
        assert window.metadata.source_word_indices == (None, 0, 1, 2, None)
        assert window.metadata.covered_source_word_indices == (0, 1, 2)
        assert window.metadata.window_index == 0

    def test_encode_unannotated_image_sliding_overflow_windows(self) -> None:
        # 4 words split across 2 overflow windows
        image = Image.new("RGB", (100, 200), color="white")
        ocr_result = OcrResult(
            words=("STORE", "STREET", "2024-01-01", "$50.00"),
            boxes=(
                (10, 10, 50, 30),
                (10, 40, 60, 60),
                (10, 70, 80, 90),
                (10, 100, 50, 120),
            ),
        )

        fake_encoding = FakeEncoding(
            {
                "input_ids": [
                    [0, 11, 12, 13, 2],
                    [0, 13, 14, 2, 1],
                ],
                "attention_mask": [
                    [1, 1, 1, 1, 1],
                    [1, 1, 1, 1, 0],
                ],
                "bbox": [
                    [
                        [0, 0, 0, 0],
                        [100, 50, 500, 150],
                        [100, 200, 600, 300],
                        [100, 350, 800, 450],
                        [0, 0, 0, 0],
                    ],
                    [
                        [0, 0, 0, 0],
                        [100, 350, 800, 450],
                        [100, 500, 500, 600],
                        [0, 0, 0, 0],
                        [0, 0, 0, 0],
                    ],
                ],
                "offset_mapping": [
                    [[0, 0], [0, 5], [0, 6], [0, 10], [0, 0]],
                    [[0, 0], [0, 10], [0, 5], [0, 0], [0, 0]],
                ],
                "overflow_to_sample_mapping": [0, 0],
                "pixel_values": ["fake_pixels_0"],
            },
            word_ids=[
                [None, 0, 1, 2, None],
                [None, 2, 3, None, None],
            ],
        )
        processor = FakeProcessor(fake_encoding)

        windows = encode_unannotated_image(
            processor=processor,
            image=image,
            ocr_result=ocr_result,
            settings=InferenceEncodingSettings(max_length=512, stride=128),
        )

        assert len(windows) == 2
        assert windows[0].metadata.covered_source_word_indices == (0, 1, 2)
        assert windows[1].metadata.covered_source_word_indices == (2, 3)
        assert windows[0].labels == (IGNORE_INDEX, 0, 0, 0, IGNORE_INDEX)
        assert windows[1].labels == (IGNORE_INDEX, 0, 0, IGNORE_INDEX, IGNORE_INDEX)

    def test_encode_unannotated_image_converts_grayscale_and_normalizes(self) -> None:
        image = Image.new("L", (100, 200), color=255)
        ocr_result = OcrResult(
            words=("TEST",),
            boxes=((10, 20, 50, 60),),
        )

        fake_encoding = FakeEncoding(
            {
                "input_ids": [[0, 99, 2]],
                "attention_mask": [[1, 1, 1]],
                "bbox": [[[0, 0, 0, 0], [100, 100, 500, 300], [0, 0, 0, 0]]],
                "offset_mapping": [[[0, 0], [0, 4], [0, 0]]],
                "overflow_to_sample_mapping": [0],
                "pixel_values": ["fake_pixels"],
            },
            word_ids=[[None, 0, None]],
        )
        processor = FakeProcessor(fake_encoding)

        windows = encode_unannotated_image(processor, image, ocr_result)
        assert len(windows) == 1
        assert processor.call is not None
        assert processor.call["images"].mode == "RGB"
        # Bounding box (10, 20, 50, 60) on (100, 200) -> [100, 100, 500, 300] in 0-1000 range
        assert processor.call["boxes"] == [[100, 100, 500, 300]]

    def test_encode_unannotated_image_validation_errors(self) -> None:
        image = Image.new("RGB", (100, 100))
        ocr_result = OcrResult(words=("HELLO",), boxes=((0, 0, 50, 50),))
        processor = MagicMock()

        # Non-Image
        with pytest.raises(InferenceValidationError, match="must be a PIL.Image.Image"):
            encode_unannotated_image(processor, "not_an_image", ocr_result)  # type: ignore[arg-type]

        # Non-OcrResult
        with pytest.raises(InferenceValidationError, match="must be an OcrResult instance"):
            encode_unannotated_image(processor, image, "not_ocr_result")  # type: ignore[arg-type]

        # Empty OcrResult
        with pytest.raises(InferenceValidationError, match="empty OCR result"):
            encode_unannotated_image(processor, image, OcrResult(words=(), boxes=()))

        # Non-callable processor
        with pytest.raises(InferenceValidationError, match="must be a callable processor"):
            encode_unannotated_image("not_callable", image, ocr_result)

        # Invalid settings type
        with pytest.raises(InferenceValidationError, match="must be InferenceEncodingSettings"):
            encode_unannotated_image(processor, image, ocr_result, settings="invalid_settings")  # type: ignore[arg-type]

    def test_encode_unannotated_image_dropped_words_raises_error(self) -> None:
        image = Image.new("RGB", (100, 100))
        ocr_result = OcrResult(
            words=("ONE", "TWO"),
            boxes=((0, 0, 10, 10), (10, 0, 20, 10)),
        )

        # Fake encoding that silently drops word index 1 (TWO)
        fake_encoding = FakeEncoding(
            {
                "input_ids": [[0, 10, 2]],
                "attention_mask": [[1, 1, 1]],
                "bbox": [[[0, 0, 0, 0], [0, 0, 100, 100], [0, 0, 0, 0]]],
                "offset_mapping": [[[0, 0], [0, 3], [0, 0]]],
                "overflow_to_sample_mapping": [0],
                "pixel_values": ["fake_pixels"],
            },
            word_ids=[[None, 0, None]],  # Missing word 1!
        )
        processor = FakeProcessor(fake_encoding)

        with pytest.raises(InferenceValidationError, match="dropped source words"):
            encode_unannotated_image(processor, image, ocr_result)


def make_prob_vector(target_label: str, target_prob: float = 0.95) -> list[float]:
    num_labels = len(LABELS)
    other_prob = (1.0 - target_prob) / (num_labels - 1)
    vec = [other_prob] * num_labels
    vec[LABEL2ID[target_label]] = target_prob
    return vec


class TestInvoicePredictor:
    """Tests for end-to-end InvoicePredictor pipeline."""

    def test_inference_pipeline_unannotated_image(self) -> None:
        # Default mock OCR: ("AEON", "CO.", "3RD", "FLR", "14/03/2018", "TOTAL", "21.50")
        image = Image.new("RGB", (300, 500), color="white")
        ocr_engine = MockOcrEngine()

        # Build fake encoding for the 7 mock words
        word_ids = [None, 0, 1, 2, 3, 4, 5, 6, None]
        seq_len = len(word_ids)
        mock_boxes = [[100, 100, 200, 200]] * len(DEFAULT_MOCK_WORDS)
        mock_offsets = [[0, 4]] * len(DEFAULT_MOCK_WORDS)
        fake_encoding = FakeEncoding(
            {
                "input_ids": [[0] + list(range(100, 100 + len(DEFAULT_MOCK_WORDS))) + [2]],
                "attention_mask": [[1] * seq_len],
                "bbox": [[[0, 0, 0, 0]] + mock_boxes + [[0, 0, 0, 0]]],
                "offset_mapping": [[[0, 0]] + mock_offsets + [[0, 0]]],
                "overflow_to_sample_mapping": [0],
                "pixel_values": ["fake_pixels"],
            },
            word_ids=[word_ids],
        )
        processor = FakeProcessor(fake_encoding)

        # Mock model forward prediction
        # Token 1: B-COMPANY, Token 2: I-COMPANY, Token 3: B-ADDRESS, Token 4: I-ADDRESS
        # Token 5: B-DATE, Token 6: O, Token 7: B-TOTAL
        mock_probs = [
            [
                make_prob_vector("O"),
                make_prob_vector("B-COMPANY", 0.98),
                make_prob_vector("I-COMPANY", 0.97),
                make_prob_vector("B-ADDRESS", 0.95),
                make_prob_vector("I-ADDRESS", 0.94),
                make_prob_vector("B-DATE", 0.99),
                make_prob_vector("O", 0.99),
                make_prob_vector("B-TOTAL", 0.96),
                make_prob_vector("O"),
            ]
        ]

        def fake_predict_fn(windows: Sequence[object]) -> list[list[list[float]]]:
            return mock_probs

        predictor = InvoicePredictor(
            model=None,
            processor=processor,
            ocr_engine=ocr_engine,
            predict_fn=fake_predict_fn,
        )

        result = predictor.predict(image)

        assert isinstance(result, InferenceResult)
        assert result.ocr_word_count == 7
        assert result.entities["company"] == "AEON CO."
        assert result.entities["address"] == "3RD FLR"
        assert result.entities["date"] == "14/03/2018"
        assert result.entities["total"] == "21.50"

        assert result.confidence["company"] == pytest.approx(0.975, abs=0.01)
        assert result.confidence["address"] == pytest.approx(0.945, abs=0.01)
        assert result.confidence["date"] == pytest.approx(0.99, abs=0.01)
        assert result.confidence["total"] == pytest.approx(0.96, abs=0.01)

        result_dict = result.to_dict()
        assert "entities" in result_dict
        assert "confidence" in result_dict
        assert "spans" in result_dict
        assert result_dict["ocr_word_count"] == 7

    def test_inference_blank_image_returns_none_fields(self) -> None:
        image = Image.new("RGB", (100, 100), color="white")
        empty_ocr_engine = MockOcrEngine(words=(), boxes=())
        processor = FakeProcessor(FakeEncoding({}, []))

        predictor = InvoicePredictor(
            model=None,
            processor=processor,
            ocr_engine=empty_ocr_engine,
            predict_fn=lambda w: [],
        )

        result = predictor.predict(image)
        assert result.ocr_word_count == 0
        assert result.entities == {
            "company": None,
            "address": None,
            "date": None,
            "total": None,
        }
        assert result.spans == []

    def test_inference_file_path_input(self, tmp_path: Path) -> None:
        img_path = tmp_path / "test_invoice.png"
        img = Image.new("RGB", (100, 100), color="white")
        img.save(img_path)

        empty_ocr_engine = MockOcrEngine(words=(), boxes=())
        predictor = InvoicePredictor(
            model=None,
            processor=FakeProcessor(FakeEncoding({}, [])),
            ocr_engine=empty_ocr_engine,
            predict_fn=lambda w: [],
        )

        result = predictor.predict(str(img_path))
        assert result.ocr_word_count == 0

    def test_inference_invalid_file_path_raises_error(self, tmp_path: Path) -> None:
        non_existent = tmp_path / "missing.png"
        predictor = InvoicePredictor(
            model=None,
            processor=MagicMock(),
        )
        with pytest.raises(InferenceValidationError, match="Image file does not exist"):
            predictor.predict(non_existent)

    def test_load_predictor_factory(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        fake_artifact = MagicMock()
        fake_artifact.model = None
        fake_artifact.processor = FakeProcessor(FakeEncoding({}, []))
        fake_artifact.metadata = {"model": {"num_labels": 9}}
        monkeypatch.setattr(
            "invoice_ai.inference.pipeline.load_exported_model",
            lambda *args, **kwargs: fake_artifact,
        )
        predictor = load_predictor(tmp_path, ocr_engine_name="mock")
        assert isinstance(predictor, InvoicePredictor)
        assert isinstance(predictor.ocr_engine, MockOcrEngine)


class TestVisualization:
    """Tests for bounding box visualization on invoice images."""

    def test_visualize_prediction_generates_annotated_image(self) -> None:
        image = Image.new("RGB", (300, 400), color="white")
        ocr_result = OcrResult(
            words=("AEON", "CO.", "TOTAL", "100.00"),
            boxes=(
                (10, 20, 60, 40),
                (70, 20, 120, 40),
                (10, 100, 60, 120),
                (70, 100, 140, 120),
            ),
        )
        prediction = InferenceResult(
            entities={"company": "AEON CO.", "address": None, "date": None, "total": "100.00"},
            confidence={"company": 0.98, "address": None, "date": None, "total": 0.95},
            spans=[
                EntitySpan(field="company", word_start=0, word_end=2, text="AEON CO.", score=0.98),
                EntitySpan(field="total", word_start=3, word_end=4, text="100.00", score=0.95),
            ],
            ocr_word_count=4,
            ocr_result=ocr_result,
        )

        annotated = visualize_prediction(image, prediction)
        assert isinstance(annotated, Image.Image)
        assert annotated.size == image.size
        assert annotated.mode == "RGB"

    def test_visualize_prediction_saves_to_file(self, tmp_path: Path) -> None:
        image = Image.new("RGB", (200, 200), color="white")
        ocr_result = OcrResult(words=("TEST",), boxes=((10, 10, 50, 50),))
        prediction = InferenceResult(
            entities={"company": "TEST", "address": None, "date": None, "total": None},
            confidence={"company": 0.90, "address": None, "date": None, "total": None},
            spans=[EntitySpan(field="company", word_start=0, word_end=1, text="TEST", score=0.90)],
            ocr_word_count=1,
            ocr_result=ocr_result,
        )

        out_path = tmp_path / "annotated.png"
        visualize_prediction(image, prediction, save_path=out_path)
        assert out_path.is_file()
        assert out_path.stat().st_size > 0

    def test_visualize_prediction_validation_errors(self) -> None:
        with pytest.raises(InferenceValidationError, match="must be a PIL.Image.Image"):
            visualize_prediction(12345, MagicMock())  # type: ignore[arg-type]

        img = Image.new("RGB", (50, 50))
        with pytest.raises(InferenceValidationError, match="must be an InferenceResult"):
            visualize_prediction(img, "not_a_prediction")  # type: ignore[arg-type]

    def test_field_colors_palette(self) -> None:
        assert "company" in FIELD_COLORS
        assert "address" in FIELD_COLORS
        assert "date" in FIELD_COLORS
        assert "total" in FIELD_COLORS
