from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from transformers import LayoutLMv3Config

from invoice_ai.config import load_config
from invoice_ai.data.dataset import PreparationSettings, ProcessedRecord, prepare_dataset
from invoice_ai.modeling import (
    ID2LABEL,
    IGNORE_INDEX,
    LABEL2ID,
    LABELS,
    NUM_LABELS,
    LayoutLMv3Settings,
    ModelConfigurationError,
    ProcessorConfigurationError,
    ProcessorEncodingError,
    build_token_classification_model,
    encode_processed_record,
    encode_processed_records,
    load_layoutlmv3_processor,
    load_token_classification_model,
    normalize_layoutlm_box,
)

DATASET_REVISION = "bffe40c26759f3376ec2b3ae9031dbba54cd587c"


class FakeSplit(list[dict[str, object]]):
    features = {"source": "synthetic-sroie"}


class FakeEncoding(dict[str, Any]):
    def __init__(self, values: dict[str, Any], word_ids: list[list[int | None]]) -> None:
        super().__init__(values)
        self._word_ids = word_ids

    def word_ids(self, batch_index: int) -> list[int | None]:
        return self._word_ids[batch_index]


class FakeImageProcessor:
    apply_ocr = False


class FakeTokenizer:
    is_fast = True


class FakeProcessor:
    image_processor = FakeImageProcessor()
    tokenizer = FakeTokenizer()

    def __init__(self, encoding: FakeEncoding) -> None:
        self.encoding = encoding
        self.call: dict[str, Any] | None = None

    def __call__(self, **kwargs: Any) -> FakeEncoding:
        self.call = kwargs
        return self.encoding


def make_raw_record(key: str) -> dict[str, object]:
    return {
        "image": object(),
        "key": key,
        "image_size": {"width": 100, "height": 200},
        "entities": {
            "company": "Store",
            "address": "Road",
            "date": "2026-09-07",
            "total": "1.00",
        },
        "words": ["Store", "Road", "2026-09-07", "1.00"],
        "bboxes": [
            [0, 0, 20, 10],
            [0, 20, 20, 30],
            [0, 40, 50, 50],
            [0, 60, 20, 70],
        ],
    }


def make_processed_record(
    tmp_path: Path,
    document_id: str = "receipt-1",
) -> ProcessedRecord:
    settings = PreparationSettings(
        dataset_repository="jsdnrs/ICDAR2019-SROIE",
        source_revision=DATASET_REVISION,
        processed_root=tmp_path / "processed",
        preparation_version="sroie-preparation-v1",
        schema_version=1,
        preprocessing_version="lexical-bio-v2",
        preprocessing_config={
            "alignment_method": "strict_normalized",
            "ambiguous_policy": "label_all_occurrences",
            "coordinate_space": "source_image",
            "lexical_split": "whitespace",
            "ocr_source": "sroie_provided",
            "reading_order": "top_left_bottom_right_source_index",
        },
        split_seed=42,
        validation_ratio=0.5,
    )
    dataset = {
        "train": FakeSplit([make_raw_record("receipt-1"), make_raw_record("receipt-2")]),
        "test": FakeSplit([make_raw_record("receipt-test")]),
    }
    prepared = prepare_dataset(dataset, settings)
    return next(record for record in prepared.records if record.document_id == document_id)


def make_settings() -> LayoutLMv3Settings:
    return LayoutLMv3Settings.from_config(load_config("configs/base.yaml"))


def make_encoding() -> FakeEncoding:
    return FakeEncoding(
        {
            "input_ids": [[0, 10, 11, 12, 2], [0, 12, 13, 2, 1]],
            "attention_mask": [[1, 1, 1, 1, 1], [1, 1, 1, 1, 0]],
            "bbox": [
                [
                    [0, 0, 0, 0],
                    [0, 0, 200, 50],
                    [0, 100, 200, 150],
                    [0, 200, 500, 250],
                    [0, 0, 0, 0],
                ],
                [
                    [0, 0, 0, 0],
                    [0, 200, 500, 250],
                    [0, 300, 200, 350],
                    [0, 0, 0, 0],
                    [0, 0, 0, 0],
                ],
            ],
            "offset_mapping": [
                [[0, 0], [0, 5], [0, 4], [0, 10], [0, 0]],
                [[0, 0], [0, 10], [0, 4], [0, 0], [0, 0]],
            ],
            "overflow_to_sample_mapping": [0, 0],
            "pixel_values": ["pixels"],
            "token_type_ids": [[0, 0, 0, 0, 0], [0, 0, 0, 0, 0]],
        },
        [
            [None, 0, 1, 2, None],
            [None, 2, 3, None, None],
        ],
    )


def test_label_contract_is_stable_and_bidirectional() -> None:
    assert LABELS == (
        "O",
        "B-COMPANY",
        "I-COMPANY",
        "B-ADDRESS",
        "I-ADDRESS",
        "B-DATE",
        "I-DATE",
        "B-TOTAL",
        "I-TOTAL",
    )
    assert NUM_LABELS == 9
    assert dict(LABEL2ID) == {label: index for index, label in enumerate(LABELS)}
    assert dict(ID2LABEL) == {index: label for index, label in enumerate(LABELS)}


def test_settings_load_approved_pinned_config() -> None:
    settings = make_settings()

    assert settings.model_id == "microsoft/layoutlmv3-base"
    assert len(settings.model_revision) == 40
    assert settings.max_length == 512
    assert settings.stride == 128
    assert settings.padding is False
    assert settings.apply_ocr is False


def test_settings_reject_non_mapping_config() -> None:
    with pytest.raises(ProcessorConfigurationError, match="root must be a mapping"):
        LayoutLMv3Settings.from_config(object())


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("model_id",), "other/model", "model.model_id"),
        (("model_revision",), "main", "immutable commit hash"),
        (("apply_ocr",), True, "model.apply_ocr"),
        (("max_length",), 256, "model.max_length"),
        (("max_length",), 512.0, "model.max_length"),
        (("overflow_enabled",), False, "overflow.enabled"),
        (("stride",), 512, "overflow.stride"),
        (("padding",), True, "Padding"),
        (("padding",), [], "Padding"),
    ],
)
def test_settings_reject_unsupported_values(
    path: tuple[str, ...], value: object, message: str
) -> None:
    values = {
        "model_id": "microsoft/layoutlmv3-base",
        "model_revision": "cfbbbff0762e6aab37086fdd4739ad14fe7d5db4",
        "formulation": "token_classification",
        "apply_ocr": False,
        "max_length": 512,
        "overflow_enabled": True,
        "stride": 128,
        "padding": False,
    }
    values[path[0]] = value

    with pytest.raises(ProcessorConfigurationError, match=message):
        LayoutLMv3Settings(**values)


def test_normalize_layoutlm_box_scales_and_clamps_source_coordinates() -> None:
    assert normalize_layoutlm_box(
        (-10, 25, 250, 125), image_width=200, image_height=100
    ) == (0, 250, 1000, 1000)


@pytest.mark.parametrize(
    ("box", "width", "height", "message"),
    [
        ((0, 0, 1), 100, 100, "four coordinates"),
        ((0, 0, 1, 1), 0, 100, "positive integer"),
        ((2, 0, 1, 1), 100, 100, "ordered coordinates"),
        ((False, 0, 1, 1), 100, 100, "must be integers"),
    ],
)
def test_normalize_layoutlm_box_rejects_malformed_values(
    box: tuple[object, ...], width: int, height: int, message: str
) -> None:
    with pytest.raises(ProcessorEncodingError, match=message):
        normalize_layoutlm_box(box, image_width=width, image_height=height)


def test_encode_record_builds_deterministic_overflow_windows(tmp_path: Path) -> None:
    record = make_processed_record(tmp_path)
    image = Image.new("RGB", (100, 200))
    processor = FakeProcessor(make_encoding())

    windows = encode_processed_record(processor, record, image, make_settings())

    assert len(windows) == 2
    assert windows[0].labels == (
        IGNORE_INDEX,
        LABEL2ID["B-COMPANY"],
        LABEL2ID["B-ADDRESS"],
        LABEL2ID["B-DATE"],
        IGNORE_INDEX,
    )
    assert windows[1].labels == (
        IGNORE_INDEX,
        LABEL2ID["B-DATE"],
        LABEL2ID["B-TOTAL"],
        IGNORE_INDEX,
        IGNORE_INDEX,
    )
    assert windows[0].metadata.covered_source_word_indices == (0, 1, 2)
    assert windows[1].metadata.covered_source_word_indices == (2, 3)
    assert windows[1].metadata.source_word_indices == (None, 2, 3, None, None)
    assert windows[0].pixel_values == windows[1].pixel_values == "pixels"
    assert "metadata" not in windows[0].model_inputs()
    assert windows[0].to_dict()["metadata"]["document_id"] == "receipt-1"

    assert processor.call is not None
    assert processor.call["text"] == ["Store", "Road", "2026-09-07", "1.00"]
    assert processor.call["boxes"] == [
        [0, 0, 200, 50],
        [0, 100, 200, 150],
        [0, 200, 500, 250],
        [0, 300, 200, 350],
    ]
    assert processor.call["return_overflowing_tokens"] is True
    assert processor.call["return_offsets_mapping"] is True
    assert processor.call["return_tensors"] is None


@pytest.mark.parametrize("mode", ["L", "RGBA", "P"])
def test_encode_record_converts_non_rgb_images_to_rgb(tmp_path: Path, mode: str) -> None:
    record = make_processed_record(tmp_path)
    processor = FakeProcessor(make_encoding())

    encode_processed_record(processor, record, Image.new(mode, (100, 200)), make_settings())

    assert processor.call is not None
    assert processor.call["images"].mode == "RGB"
    assert processor.call["images"].size == (100, 200)


def test_encode_records_preserves_record_and_window_order(tmp_path: Path) -> None:
    processor = FakeProcessor(make_encoding())
    records_and_images = [
        (make_processed_record(tmp_path, document_id), Image.new("RGB", (100, 200)))
        for document_id in ("receipt-2", "receipt-1")
    ]

    windows = encode_processed_records(processor, records_and_images, make_settings())

    assert [window.metadata.document_id for window in windows] == [
        "receipt-2",
        "receipt-2",
        "receipt-1",
        "receipt-1",
    ]
    assert [window.metadata.window_index for window in windows] == [0, 1, 0, 1]


def test_encode_record_rejects_image_dimension_mismatch(tmp_path: Path) -> None:
    record = make_processed_record(tmp_path)

    with pytest.raises(ProcessorEncodingError, match="does not match"):
        encode_processed_record(
            FakeProcessor(make_encoding()),
            record,
            Image.new("RGB", (99, 200)),
            make_settings(),
        )


def test_encode_record_rejects_invalid_attention_even_for_special_token(
    tmp_path: Path,
) -> None:
    encoding = make_encoding()
    encoding["attention_mask"][0][0] = 2

    with pytest.raises(ProcessorEncodingError, match="attention_mask values"):
        encode_processed_record(
            FakeProcessor(encoding),
            make_processed_record(tmp_path),
            Image.new("RGB", (100, 200)),
            make_settings(),
        )


def test_encode_record_rejects_silent_first_subword_label_loss(tmp_path: Path) -> None:
    encoding = make_encoding()
    encoding["offset_mapping"][0][1] = [1, 5]

    with pytest.raises(ProcessorEncodingError, match="label-bearing first subword"):
        encode_processed_record(
            FakeProcessor(encoding),
            make_processed_record(tmp_path),
            Image.new("RGB", (100, 200)),
            make_settings(),
        )


def test_load_processor_pins_revision_and_disables_ocr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}
    loaded = FakeProcessor(make_encoding())

    def fake_from_pretrained(model_id: str, **kwargs: Any) -> FakeProcessor:
        captured.update({"model_id": model_id, **kwargs})
        return loaded

    monkeypatch.setattr(
        "invoice_ai.modeling.processor.LayoutLMv3Processor.from_pretrained",
        fake_from_pretrained,
    )

    processor = load_layoutlmv3_processor(make_settings(), local_files_only=True)

    assert processor is loaded
    assert captured == {
        "model_id": "microsoft/layoutlmv3-base",
        "revision": "cfbbbff0762e6aab37086fdd4739ad14fe7d5db4",
        "apply_ocr": False,
        "local_files_only": True,
    }


def test_load_processor_rejects_malformed_loaded_components(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "invoice_ai.modeling.processor.LayoutLMv3Processor.from_pretrained",
        lambda *args, **kwargs: object(),
    )

    with pytest.raises(ProcessorConfigurationError, match="enabled OCR"):
        load_layoutlmv3_processor(make_settings())


def test_processor_entry_points_reject_wrong_settings_type(tmp_path: Path) -> None:
    with pytest.raises(ProcessorConfigurationError, match="LayoutLMv3Settings"):
        load_layoutlmv3_processor(object())
    with pytest.raises(ProcessorConfigurationError, match="LayoutLMv3Settings"):
        encode_processed_record(
            FakeProcessor(make_encoding()),
            make_processed_record(tmp_path),
            Image.new("RGB", (100, 200)),
            object(),
        )


def test_model_factories_apply_label_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: dict[str, Any] = {}

    class FakeModel:
        def __init__(self, config: LayoutLMv3Config) -> None:
            calls["config"] = config

        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs: Any) -> object:
            calls["pretrained"] = {"model_id": model_id, **kwargs}
            return "loaded-model"

    monkeypatch.setattr("invoice_ai.modeling.model.LayoutLMv3ForTokenClassification", FakeModel)
    config = LayoutLMv3Config(num_labels=2)

    built = build_token_classification_model(config)
    loaded = load_token_classification_model(make_settings(), local_files_only=True)

    assert isinstance(built, FakeModel)
    assert config.num_labels == NUM_LABELS
    assert config.label2id == dict(LABEL2ID)
    assert config.id2label == dict(ID2LABEL)
    assert loaded == "loaded-model"
    assert calls["pretrained"] == {
        "model_id": "microsoft/layoutlmv3-base",
        "revision": "cfbbbff0762e6aab37086fdd4739ad14fe7d5db4",
        "num_labels": NUM_LABELS,
        "label2id": dict(LABEL2ID),
        "id2label": dict(ID2LABEL),
        "local_files_only": True,
    }


def test_model_factories_reject_wrong_contract_types() -> None:
    with pytest.raises(ModelConfigurationError, match="LayoutLMv3Config"):
        build_token_classification_model(object())
    with pytest.raises(ModelConfigurationError, match="LayoutLMv3Settings"):
        load_token_classification_model(object())
