from copy import deepcopy

import pytest

from invoice_ai.data.split import (
    SourceDocument,
    SplitValidationError,
    generate_document_splits,
)


def make_documents(train_count: int = 20) -> list[SourceDocument]:
    return [
        *(SourceDocument(f"train-{index:02d}", "train") for index in range(train_count)),
        SourceDocument("test-02", "test"),
        SourceDocument("test-01", "test"),
    ]


def test_same_seed_and_reordered_input_produce_identical_splits() -> None:
    documents = make_documents()

    first = generate_document_splits(documents, validation_ratio=0.2, seed=42)
    second = generate_document_splits(
        list(reversed(deepcopy(documents))),
        validation_ratio=0.2,
        seed=42,
    )

    assert first == second
    assert first.to_dict() == second.to_dict()


def test_different_seeds_are_deterministic_and_preserve_source_test() -> None:
    documents = make_documents()

    seed_one = generate_document_splits(documents, validation_ratio=0.25, seed=1)
    seed_two = generate_document_splits(documents, validation_ratio=0.25, seed=2)

    assert seed_one == generate_document_splits(documents, validation_ratio=0.25, seed=1)
    assert seed_two == generate_document_splits(documents, validation_ratio=0.25, seed=2)
    assert seed_one.validation_ids != seed_two.validation_ids
    assert seed_one.test_ids == seed_two.test_ids == ("test-01", "test-02")


def test_membership_is_disjoint_exhaustive_and_has_no_duplicates() -> None:
    documents = make_documents()
    split = generate_document_splits(documents, validation_ratio=0.2, seed=42)
    train = set(split.train_ids)
    validation = set(split.validation_ids)
    test = set(split.test_ids)
    source_train = {
        document.document_id for document in documents if document.source_split == "train"
    }

    assert train.isdisjoint(validation)
    assert train.isdisjoint(test)
    assert validation.isdisjoint(test)
    assert train | validation == source_train
    assert test == {"test-01", "test-02"}
    assert len(train) + len(validation) + len(test) == len(documents)


def test_output_ids_are_sorted() -> None:
    split = generate_document_splits(
        list(reversed(make_documents())),
        validation_ratio=0.2,
        seed=42,
    )

    assert split.train_ids == tuple(sorted(split.train_ids))
    assert split.validation_ids == tuple(sorted(split.validation_ids))
    assert split.test_ids == tuple(sorted(split.test_ids))


def test_empty_input_fails_clearly() -> None:
    with pytest.raises(SplitValidationError, match="empty document collection"):
        generate_document_splits([], validation_ratio=0.2, seed=42)


def test_duplicate_document_ids_fail_even_across_source_splits() -> None:
    documents = make_documents()
    documents.append(SourceDocument("test-01", "train"))

    with pytest.raises(SplitValidationError, match="Duplicate document ID 'test-01'"):
        generate_document_splits(documents, validation_ratio=0.2, seed=42)


@pytest.mark.parametrize("ratio", [-1.0, 0.0, 1.0, 2.0, float("inf"), float("nan"), True])
def test_invalid_validation_ratio_fails(ratio: float) -> None:
    with pytest.raises(SplitValidationError, match="validation_ratio"):
        generate_document_splits(make_documents(), validation_ratio=ratio, seed=42)


def test_too_few_source_train_records_fails_clearly() -> None:
    documents = [SourceDocument("train-1", "train"), SourceDocument("test-1", "test")]

    with pytest.raises(SplitValidationError, match="At least two source-train"):
        generate_document_splits(documents, validation_ratio=0.2, seed=42)
