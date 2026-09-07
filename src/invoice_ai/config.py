"""Configuration loading utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REQUIRED_ROOT_SECTIONS = frozenset(
    {"project", "data", "preparation", "model", "training", "evaluation", "logging"}
)


class ConfigError(ValueError):
    """Raised when a project configuration is structurally invalid."""


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration and validate its required root sections."""

    config_path = Path(path)
    with config_path.open(encoding="utf-8") as stream:
        loaded = yaml.safe_load(stream)

    if not isinstance(loaded, dict):
        raise ConfigError("Configuration root must be a mapping.")

    missing = REQUIRED_ROOT_SECTIONS.difference(loaded)
    if missing:
        missing_names = ", ".join(sorted(missing))
        raise ConfigError(f"Configuration is missing required sections: {missing_names}")

    return loaded
