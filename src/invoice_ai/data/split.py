"""Deterministic, leakage-safe document-level dataset splitting."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from hashlib import sha256

SOURCE_TRAIN = "train"
SOURCE_TEST = "test"
SUPPORTED_SPLIT_STRATEGY = "seeded_document"


class SplitValidationError(ValueError):
    """Raised when source membership or split configuration is invalid."""


@dataclass(frozen=True, slots=True)
class SourceDocument:
    """Minimal source identity needed to split one receipt."""

    document_id: str
    source_split: str


@dataclass(frozen=True, slots=True)
class SplitAssignment:
    """Stable train, validation, and held-out test document membership."""

    train_ids: tuple[str, ...]
    validation_ids: tuple[str, ...]
    test_ids: tuple[str, ...]
    seed: int
    validation_ratio: float
    strategy: str = SUPPORTED_SPLIT_STRATEGY

    def __post_init__(self) -> None:
        validate_split_assignment(self)

    def ids_for(self, split: str) -> tuple[str, ...]:
        """Return document IDs for one derived split."""

        values = {
            "train": self.train_ids,
            "validation": self.validation_ids,
            "test": self.test_ids,
        }
        try:
            return values[split]
        except KeyError as error:
            raise SplitValidationError(f"Unknown derived split '{split}'.") from error

    def to_dict(self) -> dict[str, object]:
        """Return stable, JSON-serializable split membership."""

        return {
            "seed": self.seed,
            "strategy": self.strategy,
            "validation_ratio": self.validation_ratio,
            "train": list(self.train_ids),
            "validation": list(self.validation_ids),
            "test": list(self.test_ids),
        }


def generate_document_splits(
    documents: Iterable[SourceDocument],
    *,
    validation_ratio: float,
    seed: int,
    strategy: str = SUPPORTED_SPLIT_STRATEGY,
) -> SplitAssignment:
    """Split source-train documents while preserving source-test membership.

    Source-train documents are ranked by a SHA-256 digest of the seed and
    document ID. This avoids dependence on input order or random-library
    implementation details. Source-test documents are never considered by the
    train/validation assignment algorithm.
    """

    _validate_split_config(validation_ratio, seed, strategy)
    materialized = tuple(documents)
    if not materialized:
        raise SplitValidationError("Cannot split an empty document collection.")

    source_by_id: dict[str, str] = {}
    for index, document in enumerate(materialized):
        if not isinstance(document, SourceDocument):
            raise SplitValidationError(f"Document {index} must be a SourceDocument.")
        document_id = document.document_id
        if not isinstance(document_id, str) or not document_id.strip():
            raise SplitValidationError(f"Document {index} has an empty document ID.")
        if document.source_split not in {SOURCE_TRAIN, SOURCE_TEST}:
            raise SplitValidationError(
                f"Document '{document_id}' has unsupported source split "
                f"'{document.source_split}'."
            )
        if document_id in source_by_id:
            raise SplitValidationError(f"Duplicate document ID '{document_id}'.")
        source_by_id[document_id] = document.source_split

    source_train_ids = sorted(
        document_id
        for document_id, source_split in source_by_id.items()
        if source_split == SOURCE_TRAIN
    )
    source_test_ids = tuple(
        sorted(
            document_id
            for document_id, source_split in source_by_id.items()
            if source_split == SOURCE_TEST
        )
    )
    if len(source_train_ids) < 2:
        raise SplitValidationError(
            "At least two source-train documents are required for non-empty train and "
            "validation splits."
        )
    if not source_test_ids:
        raise SplitValidationError("At least one source-test document is required.")

    ranked_train_ids = sorted(
        source_train_ids,
        key=lambda document_id: (_seeded_rank(seed, document_id), document_id),
    )
    validation_count = min(
        len(ranked_train_ids) - 1,
        max(1, math.floor(len(ranked_train_ids) * validation_ratio + 0.5)),
    )
    validation_ids = tuple(sorted(ranked_train_ids[:validation_count]))
    train_ids = tuple(sorted(ranked_train_ids[validation_count:]))
    assignment = SplitAssignment(
        train_ids=train_ids,
        validation_ids=validation_ids,
        test_ids=source_test_ids,
        seed=seed,
        validation_ratio=validation_ratio,
        strategy=strategy,
    )
    validate_source_membership(assignment, source_by_id)
    return assignment


def validate_split_assignment(assignment: SplitAssignment) -> None:
    """Validate ordering, configuration, and pairwise disjoint membership."""

    _validate_split_config(
        assignment.validation_ratio,
        assignment.seed,
        assignment.strategy,
    )
    split_ids = {
        "train": assignment.train_ids,
        "validation": assignment.validation_ids,
        "test": assignment.test_ids,
    }
    for split, identifiers in split_ids.items():
        if not identifiers:
            raise SplitValidationError(f"Derived split '{split}' must not be empty.")
        if tuple(sorted(identifiers)) != identifiers:
            raise SplitValidationError(f"Derived split '{split}' IDs must be sorted.")
        if len(set(identifiers)) != len(identifiers):
            raise SplitValidationError(f"Derived split '{split}' contains duplicate IDs.")

    names = tuple(split_ids)
    for index, left_name in enumerate(names):
        for right_name in names[index + 1 :]:
            overlap = set(split_ids[left_name]).intersection(split_ids[right_name])
            if overlap:
                raise SplitValidationError(
                    f"Derived splits '{left_name}' and '{right_name}' overlap: "
                    f"{', '.join(sorted(overlap))}."
                )


def validate_source_membership(
    assignment: SplitAssignment,
    source_by_id: Mapping[str, str],
) -> None:
    """Ensure source-train is partitioned and source-test is unchanged."""

    validate_split_assignment(assignment)
    source_train = {
        document_id
        for document_id, source_split in source_by_id.items()
        if source_split == SOURCE_TRAIN
    }
    source_test = {
        document_id
        for document_id, source_split in source_by_id.items()
        if source_split == SOURCE_TEST
    }
    unsupported = {
        source_split
        for source_split in source_by_id.values()
        if source_split not in {SOURCE_TRAIN, SOURCE_TEST}
    }
    if unsupported:
        raise SplitValidationError(
            f"Unsupported source splits: {', '.join(sorted(unsupported))}."
        )

    derived_train = set(assignment.train_ids)
    derived_validation = set(assignment.validation_ids)
    derived_test = set(assignment.test_ids)
    if derived_train.union(derived_validation) != source_train:
        missing = source_train.difference(derived_train, derived_validation)
        unexpected = derived_train.union(derived_validation).difference(source_train)
        raise SplitValidationError(
            "Train/validation membership does not exactly partition source train "
            f"(missing={sorted(missing)}, unexpected={sorted(unexpected)})."
        )
    if derived_test != source_test:
        missing = source_test.difference(derived_test)
        unexpected = derived_test.difference(source_test)
        raise SplitValidationError(
            "Held-out test membership differs from source test "
            f"(missing={sorted(missing)}, unexpected={sorted(unexpected)})."
        )
    if len(derived_train) + len(derived_validation) + len(derived_test) != len(source_by_id):
        raise SplitValidationError("A document was lost or duplicated across derived splits.")


def _validate_split_config(validation_ratio: float, seed: int, strategy: str) -> None:
    if (
        isinstance(validation_ratio, bool)
        or not isinstance(validation_ratio, (int, float))
        or not math.isfinite(validation_ratio)
        or not 0 < validation_ratio < 1
    ):
        raise SplitValidationError("validation_ratio must be a finite number between 0 and 1.")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise SplitValidationError("split seed must be an integer.")
    if strategy != SUPPORTED_SPLIT_STRATEGY:
        raise SplitValidationError(
            f"Unsupported split strategy '{strategy}'; expected '{SUPPORTED_SPLIT_STRATEGY}'."
        )


def _seeded_rank(seed: int, document_id: str) -> bytes:
    return sha256(f"{seed}\0{document_id}".encode()).digest()
