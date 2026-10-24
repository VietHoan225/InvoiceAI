from __future__ import annotations

import builtins
from typing import Any

import pytest

from invoice_ai.training import (
    CollationError,
    LayoutLMv3DataCollator,
    collate_layoutlmv3_features,
)


class FakeTokenizer:
    def __init__(self, padding_side: str = "right") -> None:
        self.padding_side = padding_side

    def pad(
        self,
        features: list[dict[str, list[int]]],
        *,
        padding: str,
        pad_to_multiple_of: int | None,
        return_tensors: None,
    ) -> dict[str, list[list[int]]]:
        assert padding == "longest"
        assert return_tensors is None
        target = max(len(feature["input_ids"]) for feature in features)
        if pad_to_multiple_of is not None:
            target = ((target + pad_to_multiple_of - 1) // pad_to_multiple_of) * pad_to_multiple_of
        result: dict[str, list[list[int]]] = {
            name: [] for name in features[0]
        }
        for feature in features:
            padding_length = target - len(feature["input_ids"])
            for name, values in feature.items():
                pad_value = 0 if name == "attention_mask" else 99
                pads = [pad_value] * padding_length
                padded = values + pads if self.padding_side == "right" else pads + values
                result[name].append(padded)
        return result


def make_feature(length: int, *, token_type_ids: bool = False) -> dict[str, Any]:
    feature: dict[str, Any] = {
        "attention_mask": [1] * length,
        "bbox": [[index, 0, index + 1, 1] for index in range(length)],
        "input_ids": list(range(1, length + 1)),
        "labels": list(range(length)),
        "pixel_values": [[[float(length)]]],
    }
    if token_type_ids:
        feature["token_type_ids"] = [0] * length
    return feature


def test_dynamic_collator_right_pads_labels_and_boxes_together() -> None:
    first = make_feature(2)
    second = make_feature(3)

    batch = collate_layoutlmv3_features(
        FakeTokenizer(),
        [first, second],
        pad_to_multiple_of=4,
    )

    assert batch["input_ids"] == [[1, 2, 99, 99], [1, 2, 3, 99]]
    assert batch["attention_mask"] == [[1, 1, 0, 0], [1, 1, 1, 0]]
    assert batch["labels"] == [[0, 1, -100, -100], [0, 1, 2, -100]]
    assert batch["bbox"][0][-2:] == [[0, 0, 0, 0], [0, 0, 0, 0]]
    assert batch["pixel_values"] == [first["pixel_values"], second["pixel_values"]]


def test_dynamic_collator_respects_left_padding_and_token_types() -> None:
    batch = collate_layoutlmv3_features(
        FakeTokenizer("left"),
        [make_feature(1, token_type_ids=True), make_feature(2, token_type_ids=True)],
    )

    assert batch["input_ids"][0] == [99, 1]
    assert batch["token_type_ids"][0] == [99, 0]
    assert batch["labels"][0] == [-100, 0]
    assert batch["bbox"][0][0] == [0, 0, 0, 0]


@pytest.mark.parametrize(
    ("features", "message"),
    [
        ([], "at least one"),
        ([{"input_ids": [1]}], "missing required"),
        ([make_feature(0)], "non-zero"),
        (
            [make_feature(1), make_feature(1, token_type_ids=True)],
            "present in every feature",
        ),
    ],
)
def test_dynamic_collator_rejects_malformed_features(
    features: list[dict[str, Any]],
    message: str,
) -> None:
    with pytest.raises(CollationError, match=message):
        collate_layoutlmv3_features(FakeTokenizer(), features)


def test_torch_conversion_fails_clearly_when_modeling_extra_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    collator = LayoutLMv3DataCollator(FakeTokenizer())
    original_import = builtins.__import__

    def import_without_torch(
        name: str,
        globals: Any = None,
        locals: Any = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ) -> Any:
        if name == "torch":
            raise ImportError("test")
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", import_without_torch)

    with pytest.raises(CollationError, match="PyTorch is required"):
        collator([make_feature(2)])
