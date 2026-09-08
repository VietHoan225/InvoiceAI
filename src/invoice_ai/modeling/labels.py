"""Stable token-classification labels for SROIE Task 3."""

from __future__ import annotations

from types import MappingProxyType

LABELS = (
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
NUM_LABELS = len(LABELS)

LABEL2ID = MappingProxyType({label: index for index, label in enumerate(LABELS)})
ID2LABEL = MappingProxyType({index: label for index, label in enumerate(LABELS)})

# Hugging Face uses these lowercase names on model configurations.
label2id = LABEL2ID
id2label = ID2LABEL
