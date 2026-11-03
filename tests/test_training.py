from __future__ import annotations

import gc
import json
import sys
import weakref
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml
from PIL import Image

from invoice_ai.modeling import ModelInputWindow, WindowMetadata
from invoice_ai.training import (
    ModelWindowDataset,
    ProvenanceCallback,
    TrainingConfigurationError,
    TrainingPipelineError,
    TrainingSettings,
    build_run_metadata,
    build_training_plan,
    run_training,
    training_argument_values,
    validate_output_directory,
    validate_resume_checkpoint,
    write_run_files,
)
from invoice_ai.training.runner import _LazyImageLookup

FINGERPRINT = "a" * 64


def load_profile(name: str = "base.yaml") -> dict[str, Any]:
    loaded = yaml.safe_load(Path("configs", name).read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return loaded


def make_window(document_id: str = "receipt-1") -> ModelInputWindow:
    return ModelInputWindow(
        input_ids=(101, 102),
        attention_mask=(1, 1),
        bbox=((0, 0, 0, 0), (1, 1, 2, 2)),
        pixel_values=[[[0.0]]],
        labels=(-100, 0),
        metadata=WindowMetadata(
            document_id=document_id,
            window_index=0,
            overflow_to_sample_mapping=0,
            source_word_indices=(None, 0),
            covered_source_word_indices=(0,),
        ),
    )


def make_raw_record(key: str) -> dict[str, Any]:
    return {
        "image": Image.new("RGB", (100, 200), "white"),
        "key": key,
        "image_size": {"width": 100, "height": 200},
        "entities": {
            "company": "Store",
            "address": "Road",
            "date": "2026-09-08",
            "total": "1.00",
        },
        "words": ["Store", "Road", "2026-09-08", "1.00"],
        "bboxes": [
            [0, 0, 20, 10],
            [0, 20, 20, 30],
            [0, 40, 50, 50],
            [0, 60, 20, 70],
        ],
    }


def test_baseline_profile_validates_effective_batch_and_trainer_arguments() -> None:
    settings = TrainingSettings.from_config(load_profile())
    arguments = training_argument_values(settings)

    assert settings.profile == "baseline_t4"
    assert settings.effective_batch_size == 16
    assert settings.to_dict()["effective_batch_size"] == 16
    assert "expected_effective_batch_size" not in settings.to_dict()
    assert arguments["gradient_accumulation_steps"] == 8
    assert arguments["eval_strategy"] == "epoch"
    assert arguments["warmup_steps"] == 0.1
    assert arguments["use_cpu"] is False
    assert arguments["dataloader_pin_memory"] is True


def test_debug_profile_forces_cpu_and_preserves_batch_contract() -> None:
    settings = TrainingSettings.from_config(load_profile("debug_cpu.yaml"))

    assert settings.device == "cpu"
    assert settings.use_cpu is True
    assert settings.effective_batch_size == 2
    assert training_argument_values(settings)["dataloader_pin_memory"] is False


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (
            lambda config: config["training"].update(effective_batch_size=15),
            "does not match",
        ),
        (
            lambda config: config["training"].update(bf16=True),
            "bf16=false",
        ),
        (
            lambda config: config["training"].update(num_train_epochs=11),
            "must not exceed",
        ),
        (
            lambda config: config["training"].update(output_dir="models/run"),
            "ignored output root",
        ),
    ],
)
def test_training_configuration_rejects_unsafe_or_inconsistent_values(
    mutate: Any,
    message: str,
) -> None:
    config = load_profile()
    mutate(config)

    with pytest.raises(TrainingConfigurationError, match=message):
        TrainingSettings.from_config(config)


def test_runtime_world_size_must_preserve_configured_effective_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = load_profile()
    monkeypatch.setenv("WORLD_SIZE", "2")

    with pytest.raises(TrainingConfigurationError, match="calculated 32"):
        build_training_plan(config)


@pytest.mark.parametrize(
    ("available", "device_name", "message"),
    [
        (False, "none", "available CUDA"),
        (True, "NVIDIA L4", "Tesla T4"),
    ],
)
def test_t4_runtime_rejects_missing_or_wrong_accelerator(
    available: bool,
    device_name: str,
    message: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from invoice_ai.training import runner as training_runner

    fake_cuda = SimpleNamespace(
        is_available=lambda: available,
        get_device_name=lambda _: device_name,
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=fake_cuda))
    settings = TrainingSettings.from_config(load_profile())

    with pytest.raises(TrainingPipelineError, match=message):
        training_runner._validate_training_runtime(settings)


def test_output_directory_requires_generated_root() -> None:
    assert validate_output_directory(Path("/tmp/project/artifacts/run")).name == "run"

    with pytest.raises(TrainingConfigurationError, match="safe output path"):
        validate_output_directory(Path("artifacts/../data"))


def test_training_plan_is_offline_and_contains_pinned_inputs() -> None:
    plan = build_training_plan(load_profile(), world_size=1)

    assert plan["dry_run"] is True
    assert plan["network_or_model_loading_performed"] is False
    assert plan["dataset"]["dataset_revision"] == "bffe40c26759f3376ec2b3ae9031dbba54cd587c"
    assert plan["model"]["model_revision"] == "cfbbbff0762e6aab37086fdd4739ad14fe7d5db4"
    assert plan["training"]["effective_batch_size"] == 16


def test_model_window_dataset_exposes_only_model_inputs() -> None:
    dataset = ModelWindowDataset([make_window()])

    assert len(dataset) == 1
    assert "metadata" not in dataset[0]
    assert dataset[0]["labels"] == [-100, 0]

    with pytest.raises(TrainingPipelineError, match="must not be empty"):
        ModelWindowDataset([])


def test_run_metadata_records_resolved_sources_and_environment(tmp_path: Path) -> None:
    config = load_profile("debug_cpu.yaml")
    settings = TrainingSettings.from_config(config)
    metadata = build_run_metadata(
        config,
        preprocessing_fingerprint=FINGERPRINT,
        training_settings=settings,
        repository_root=tmp_path,
    )

    assert len(metadata["configuration_sha256"]) == 64
    assert metadata["dataset"]["preprocessing_fingerprint"] == FINGERPRINT
    assert metadata["model"]["num_labels"] == 9
    assert metadata["training"]["effective_batch_size"] == 2
    assert metadata["git"] == {"commit_sha": None, "dirty": None}
    assert set(metadata["environment"]["packages"]) == {
        "accelerate",
        "datasets",
        "invoice-ai",
        "torch",
        "transformers",
    }


def test_provenance_callback_writes_run_files_into_checkpoint(tmp_path: Path) -> None:
    output_dir = tmp_path / "artifacts" / "run"
    callback = ProvenanceCallback({"metadata_version": 1}, {"training": {"seed": 42}})

    callback.on_save(
        SimpleNamespace(output_dir=str(output_dir)),
        SimpleNamespace(global_step=7),
        SimpleNamespace(),
    )

    checkpoint = output_dir / "checkpoint-7"
    assert json.loads((checkpoint / "run_metadata.json").read_text(encoding="utf-8")) == {
        "metadata_version": 1
    }
    assert json.loads((checkpoint / "resolved_config.json").read_text(encoding="utf-8")) == {
        "training": {"seed": 42}
    }


def test_resume_requires_explicit_compatible_checkpoint(tmp_path: Path) -> None:
    output_dir = tmp_path / "artifacts" / "run"
    checkpoint = output_dir / "checkpoint-3"
    checkpoint.mkdir(parents=True)
    (checkpoint / "trainer_state.json").write_text("{}\n", encoding="utf-8")
    metadata = {
        "configuration_sha256": "b" * 64,
        "dataset": {"fingerprint": FINGERPRINT},
        "git": {"commit_sha": None, "dirty": None},
        "model": {"model_id": "model"},
        "training": {"seed": 42},
    }
    write_run_files(checkpoint, metadata, {"training": {"seed": 42}})

    assert (
        validate_resume_checkpoint(
            checkpoint,
            output_dir=output_dir,
            expected_metadata=metadata,
        )
        == checkpoint
    )

    incompatible = deepcopy(metadata)
    incompatible["training"]["seed"] = 9
    with pytest.raises(TrainingPipelineError, match="current training"):
        validate_resume_checkpoint(
            checkpoint,
            output_dir=output_dir,
            expected_metadata=incompatible,
        )

    with pytest.raises(TrainingPipelineError, match="explicit checkpoint-N"):
        validate_resume_checkpoint(output_dir, output_dir=output_dir)


def test_new_run_refuses_nonempty_output_directory(tmp_path: Path) -> None:
    config = load_profile("debug_cpu.yaml")
    output_dir = tmp_path / "artifacts" / "existing"
    output_dir.mkdir(parents=True)
    (output_dir / "old.txt").write_text("old", encoding="utf-8")
    config["training"]["output_dir"] = str(output_dir)

    with pytest.raises(TrainingPipelineError, match="not empty"):
        run_training(config)


def test_run_training_orchestrates_preparation_encoding_and_trainer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = load_profile("debug_cpu.yaml")
    config["data"]["raw_root"] = str(tmp_path / "raw")
    config["data"]["processed_root"] = str(tmp_path / "processed")
    config["data"]["excluded_records"] = []
    config["data"].pop("ocr_source")
    config["preparation"]["split"]["validation_ratio"] = 0.5
    output_dir = tmp_path / "artifacts" / "debug"
    config["training"]["output_dir"] = str(output_dir)
    source_dataset = {
        "train": [make_raw_record("train-2"), make_raw_record("train-1")],
        "test": [make_raw_record("test-1")],
    }
    calls: dict[str, Any] = {}

    def load_dataset(repository: str, revision: str, cache_dir: Path) -> dict[str, Any]:
        calls["dataset"] = (repository, revision, cache_dir, cache_dir.is_dir())
        return source_dataset

    def encode_records(
        processor: Any,
        records_and_images: Any,
        settings: Any,
    ) -> tuple[ModelInputWindow, ...]:
        pairs = list(records_and_images)
        calls.setdefault("encoded_splits", []).append(
            [record.document_id for record, _ in pairs]
        )
        return tuple(make_window(record.document_id) for record, _ in pairs)

    class FakeTrainer:
        def __init__(self) -> None:
            self.state = SimpleNamespace(global_step=4)
            self.saved_metrics: tuple[str, dict[str, float]] | None = None
            self.saved_state = False

        def train(self, *, resume_from_checkpoint: str | None) -> Any:
            calls["resume"] = resume_from_checkpoint
            return SimpleNamespace(metrics={"train_loss": 0.25, "epoch": 1.0})

        def save_metrics(self, split: str, metrics: dict[str, float]) -> None:
            self.saved_metrics = (split, metrics)

        def save_state(self) -> None:
            self.saved_state = True

    trainer = FakeTrainer()

    def build_fake_trainer(
        settings: TrainingSettings,
        **kwargs: Any,
    ) -> FakeTrainer:
        calls["trainer_settings"] = settings
        calls["train_size"] = len(kwargs["train_dataset"])
        calls["eval_size"] = len(kwargs["eval_dataset"])
        calls["callback"] = kwargs["callbacks"][0]
        return trainer

    monkeypatch.setattr("invoice_ai.training.runner._validate_training_runtime", lambda _: None)
    monkeypatch.setattr("invoice_ai.training.runner._set_deterministic_seed", lambda _: None)
    monkeypatch.setattr("invoice_ai.training.runner.encode_processed_records", encode_records)
    monkeypatch.setattr("invoice_ai.training.runner.build_trainer", build_fake_trainer)
    processor = SimpleNamespace(
        tokenizer=SimpleNamespace(padding_side="right", pad=lambda *args, **kwargs: {})
    )

    result = run_training(
        config,
        dataset_loader=load_dataset,
        processor_loader=lambda _: processor,
        model_loader=lambda _: object(),
        repository_root=tmp_path,
    )

    assert result.global_step == 4
    assert result.train_loss == 0.25
    assert result.resumed_from_checkpoint is None
    assert calls["dataset"][0:2] == (
        "jsdnrs/ICDAR2019-SROIE",
        "bffe40c26759f3376ec2b3ae9031dbba54cd587c",
    )
    assert calls["dataset"][3] is True
    assert calls["encoded_splits"] == [["train-1"], ["train-2"]]
    assert calls["train_size"] == 1
    assert calls["eval_size"] == 1
    assert isinstance(calls["callback"], ProvenanceCallback)
    assert calls["resume"] is None
    assert trainer.saved_metrics == ("train", {"train_loss": 0.25, "epoch": 1.0})
    assert trainer.saved_state is True

    resolved = json.loads(
        (output_dir / "resolved_config.json").read_text(encoding="utf-8")
    )
    metadata = json.loads(
        (output_dir / "run_metadata.json").read_text(encoding="utf-8")
    )
    assert resolved["training"]["output_dir"] == str(output_dir)
    assert resolved["training"]["use_cpu"] is True
    assert metadata["dataset"]["preprocessing_fingerprint"]


class _OnDemandImages:
    """Hugging Face-like split that decodes an image only when a row is indexed."""

    column_names = ["key", "image"]

    def __init__(self, keys: list[str]) -> None:
        self._keys = keys
        self.created: list[weakref.ref[Image.Image]] = []

    def __len__(self) -> int:
        return len(self._keys)

    def __iter__(self) -> Any:
        raise AssertionError("Building the lookup must not iterate (decode) every record.")

    def __getitem__(self, item: Any) -> Any:
        if item == "key":
            return list(self._keys)
        image = Image.new("RGB", (4, 4))
        self.created.append(weakref.ref(image))
        return {"key": self._keys[item], "image": image}

    def alive(self) -> int:
        gc.collect()
        return sum(reference() is not None for reference in self.created)


def test_image_lookup_decodes_one_image_at_a_time() -> None:
    train = _OnDemandImages([f"train-{index}" for index in range(10)])
    test = _OnDemandImages(["test-0", "test-1"])
    lookup = _LazyImageLookup({"train": train, "test": test})

    assert not train.created and not test.created
    peak = 0
    for document_id in [f"train-{index}" for index in range(10)] + ["test-0", "test-1"]:
        image = lookup[document_id]
        assert image.size == (4, 4)
        peak = max(peak, train.alive() + test.alive())
        del image
    assert peak == 1
    assert train.alive() + test.alive() == 0
    assert "train-3" in lookup and "missing" not in lookup


def test_image_lookup_rejects_bad_sources() -> None:
    with pytest.raises(TrainingPipelineError, match="missing required split 'test'"):
        _LazyImageLookup({"train": [make_raw_record("a")]})
    with pytest.raises(TrainingPipelineError, match="Duplicate source document ID 'a'"):
        _LazyImageLookup({"train": [make_raw_record("a")], "test": [make_raw_record("a")]})

    broken = make_raw_record("a")
    broken["image"] = None
    lookup = _LazyImageLookup({"train": [broken], "test": [make_raw_record("b")]})
    with pytest.raises(TrainingPipelineError, match="must expose a PIL image"):
        lookup["a"]
