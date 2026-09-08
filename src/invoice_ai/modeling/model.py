"""Small LayoutLMv3 token-classification model factories."""

from __future__ import annotations

from transformers import LayoutLMv3Config, LayoutLMv3ForTokenClassification

from invoice_ai.config import ConfigError
from invoice_ai.modeling.labels import ID2LABEL, LABEL2ID, NUM_LABELS
from invoice_ai.modeling.processor import LayoutLMv3Settings


class ModelConfigurationError(ConfigError):
    """Raised when a token-classification model contract is malformed."""


def build_token_classification_model(
    config: LayoutLMv3Config,
) -> LayoutLMv3ForTokenClassification:
    """Construct a model from a local config with the approved label contract."""

    if not isinstance(config, LayoutLMv3Config):
        raise ModelConfigurationError("config must be a LayoutLMv3Config.")
    config.num_labels = NUM_LABELS
    config.label2id = dict(LABEL2ID)
    config.id2label = dict(ID2LABEL)
    return LayoutLMv3ForTokenClassification(config)


def load_token_classification_model(
    settings: LayoutLMv3Settings,
    *,
    local_files_only: bool = False,
) -> LayoutLMv3ForTokenClassification:
    """Load the pinned base checkpoint with a nine-label classification head."""

    if not isinstance(settings, LayoutLMv3Settings):
        raise ModelConfigurationError("settings must be LayoutLMv3Settings.")
    return LayoutLMv3ForTokenClassification.from_pretrained(
        settings.model_id,
        revision=settings.model_revision,
        num_labels=NUM_LABELS,
        label2id=dict(LABEL2ID),
        id2label=dict(ID2LABEL),
        local_files_only=local_files_only,
    )
