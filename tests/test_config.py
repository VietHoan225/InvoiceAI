from pathlib import Path

import pytest

from invoice_ai.config import REQUIRED_ROOT_SECTIONS, ConfigError, load_config


def test_base_config_contains_approved_foundation_values() -> None:
    config = load_config(Path("configs/base.yaml"))

    assert REQUIRED_ROOT_SECTIONS.issubset(config)
    assert config["data"]["dataset_id"] == "jsdnrs/ICDAR2019-SROIE"
    assert len(config["data"]["dataset_revision"]) == 40
    assert config["data"]["raw_root"] == "data/raw/sroie"
    assert config["data"]["processed_root"] == "data/processed/sroie"
    assert config["data"]["manifest_filename"] == "manifest.json"
    assert config["preparation"]["version"] == "sroie-preparation-v1"
    assert config["preparation"]["schema_version"] == 1
    assert config["preparation"]["preprocessing"]["coordinate_space"] == "source_image"
    assert config["preparation"]["split"] == {
        "strategy": "seeded_document",
        "seed": 42,
        "validation_ratio": 0.1,
    }
    assert config["model"]["model_id"] == "microsoft/layoutlmv3-base"
    assert len(config["model"]["model_revision"]) == 40
    assert config["model"]["apply_ocr"] is False
    assert config["model"]["max_length"] == 512
    assert config["model"]["padding"] is False
    assert config["model"]["overflow"]["enabled"] is True
    assert len(config["model"]["labels"]) == 9
    assert config["training"]["per_device_train_batch_size"] == 2
    assert config["training"]["gradient_accumulation_steps"] == 8
    assert config["training"]["effective_batch_size"] == 16
    assert config["training"]["fp16"] is True
    assert config["training"]["gradient_checkpointing"] is False
    assert config["evaluation"]["primary_metric"] == "field_exact_match_f1"


def test_load_config_rejects_non_mapping_root(tmp_path: Path) -> None:
    config_path = tmp_path / "invalid.yaml"
    config_path.write_text("- not\n- a\n- mapping\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="root must be a mapping"):
        load_config(config_path)


def test_load_config_reports_missing_sections(tmp_path: Path) -> None:
    config_path = tmp_path / "incomplete.yaml"
    config_path.write_text("project:\n  name: invoice-ai\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="missing required sections"):
        load_config(config_path)
