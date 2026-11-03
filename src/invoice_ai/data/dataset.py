"""Reproducible processed records and manifests for Milestone 4."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from numbers import Integral
from pathlib import Path
from typing import Any
from urllib.parse import quote

from invoice_ai import __version__
from invoice_ai.config import ConfigError
from invoice_ai.data.alignment import ENTITY_FIELDS, AlignmentStatus, FieldAlignment
from invoice_ai.data.download import validate_immutable_revision
from invoice_ai.data.exclusions import (
    RecordExclusion,
    apply_exclusions,
    parse_record_exclusions,
)
from invoice_ai.data.ocr_files import OCR_SOURCE_KIND, OcrProvenance
from invoice_ai.data.preprocessing import BIO_LABELS, preprocess_sroie_record
from invoice_ai.data.schema import inventory_dataset
from invoice_ai.data.split import (
    SOURCE_TEST,
    SOURCE_TRAIN,
    SUPPORTED_SPLIT_STRATEGY,
    SourceDocument,
    SplitAssignment,
    generate_document_splits,
)
from invoice_ai.data.sroie import LexicalWord

DERIVED_SPLITS = ("train", "validation", "test")
SUPPORTED_PREPARATION_VERSION = "sroie-preparation-v1"
SUPPORTED_SCHEMA_VERSION = 1
SUPPORTED_PREPROCESSING_VERSION = "lexical-bio-v2"
SUPPORTED_PREPROCESSING_CONFIG = {
    "alignment_method": "strict_normalized",
    "ambiguous_policy": "label_all_occurrences",
    "coordinate_space": "source_image",
    "lexical_split": "whitespace",
    "ocr_source": "sroie_provided",
    "reading_order": "top_left_bottom_right_source_index",
}
VOLATILE_FINGERPRINT_KEYS = frozenset(
    {
        "acquired_at",
        "created_at",
        "generated_at",
        "timestamp",
        "timestamp_utc",
        "updated_at",
    }
)


class DatasetPreparationError(ValueError):
    """Raised when processed records cannot be prepared safely."""


@dataclass(frozen=True, slots=True)
class PreparationSettings:
    """Validated configuration for the Milestone 4 preparation layer."""

    dataset_repository: str
    source_revision: str
    processed_root: Path
    preparation_version: str
    schema_version: int
    preprocessing_version: str
    preprocessing_config: Mapping[str, Any]
    split_seed: int
    validation_ratio: float
    split_strategy: str = SUPPORTED_SPLIT_STRATEGY
    excluded_records: tuple[RecordExclusion, ...] = ()
    ocr_source: OcrProvenance | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.dataset_repository, str) or not self.dataset_repository.strip():
            raise ConfigError("data.dataset_id must be a non-empty string.")
        object.__setattr__(
            self,
            "source_revision",
            validate_immutable_revision(self.source_revision),
        )
        object.__setattr__(self, "processed_root", Path(self.processed_root))
        for name, value in (
            ("preparation_version", self.preparation_version),
            ("preprocessing_version", self.preprocessing_version),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ConfigError(f"preparation.{name} must be a non-empty string.")
        if isinstance(self.schema_version, bool) or not isinstance(self.schema_version, int):
            raise ConfigError("preparation.schema_version must be an integer.")
        if self.schema_version <= 0:
            raise ConfigError("preparation.schema_version must be positive.")
        if not isinstance(self.preprocessing_config, Mapping):
            raise ConfigError("preparation.preprocessing must be a mapping.")
        if self.preparation_version != SUPPORTED_PREPARATION_VERSION:
            raise ConfigError(
                f"Unsupported preparation.version '{self.preparation_version}'."
            )
        if self.schema_version != SUPPORTED_SCHEMA_VERSION:
            raise ConfigError(f"Unsupported preparation.schema_version '{self.schema_version}'.")
        if self.preprocessing_version != SUPPORTED_PREPROCESSING_VERSION:
            raise ConfigError(
                "Unsupported preparation.preprocessing_version "
                f"'{self.preprocessing_version}'."
            )
        if dict(self.preprocessing_config) != SUPPORTED_PREPROCESSING_CONFIG:
            raise ConfigError(
                "preparation.preprocessing must exactly describe the implemented "
                "source-coordinate lexical BIO pipeline."
            )
        if isinstance(self.split_seed, bool) or not isinstance(self.split_seed, int):
            raise ConfigError("preparation.split.seed must be an integer.")
        if (
            isinstance(self.validation_ratio, bool)
            or not isinstance(self.validation_ratio, (int, float))
            or not math.isfinite(self.validation_ratio)
            or not 0 < self.validation_ratio < 1
        ):
            raise ConfigError(
                "preparation.split.validation_ratio must be a finite number between 0 and 1."
            )
        if self.split_strategy != SUPPORTED_SPLIT_STRATEGY:
            raise ConfigError(
                f"Unsupported preparation.split.strategy '{self.split_strategy}'."
            )

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> PreparationSettings:
        """Build settings from the project configuration."""

        data = config.get("data")
        preparation = config.get("preparation")
        if not isinstance(data, Mapping):
            raise ConfigError("Configuration section 'data' must be a mapping.")
        if not isinstance(preparation, Mapping):
            raise ConfigError("Configuration section 'preparation' must be a mapping.")
        split = preparation.get("split")
        preprocessing = preparation.get("preprocessing")
        if not isinstance(split, Mapping):
            raise ConfigError("preparation.split must be a mapping.")
        if not isinstance(preprocessing, Mapping):
            raise ConfigError("preparation.preprocessing must be a mapping.")

        required = {
            "dataset_repository": data.get("dataset_id"),
            "source_revision": data.get("dataset_revision"),
            "processed_root": data.get("processed_root"),
            "preparation_version": preparation.get("version"),
            "schema_version": preparation.get("schema_version"),
            "preprocessing_version": preparation.get("preprocessing_version"),
            "split_seed": split.get("seed"),
            "validation_ratio": split.get("validation_ratio"),
            "split_strategy": split.get("strategy"),
        }
        missing = [name for name, value in required.items() if value is None]
        if missing:
            raise ConfigError(
                "Preparation configuration is missing required values: "
                + ", ".join(sorted(missing))
            )
        if not isinstance(required["processed_root"], str):
            raise ConfigError("data.processed_root must be a path string.")
        if not isinstance(required["dataset_repository"], str):
            raise ConfigError("data.dataset_id must be a string.")
        if not isinstance(required["source_revision"], str):
            raise ConfigError("data.dataset_revision must be a string.")
        if not isinstance(required["preparation_version"], str):
            raise ConfigError("preparation.version must be a string.")
        if not isinstance(required["preprocessing_version"], str):
            raise ConfigError("preparation.preprocessing_version must be a string.")

        return cls(
            dataset_repository=required["dataset_repository"],
            source_revision=required["source_revision"],
            processed_root=Path(required["processed_root"]),
            preparation_version=required["preparation_version"],
            schema_version=required["schema_version"],
            preprocessing_version=required["preprocessing_version"],
            preprocessing_config=dict(preprocessing),
            split_seed=required["split_seed"],
            validation_ratio=required["validation_ratio"],
            split_strategy=required["split_strategy"],
            excluded_records=parse_record_exclusions(config),
        )


@dataclass(frozen=True, slots=True)
class ImageReference:
    """Stable reference to the image field in the immutable source dataset."""

    uri: str
    source_field: str = "image"
    kind: str = "source_dataset_record"

    def __post_init__(self) -> None:
        if not isinstance(self.uri, str) or not self.uri.strip():
            raise DatasetPreparationError("Image reference URI must be non-empty.")
        if self.source_field != "image":
            raise DatasetPreparationError("Image reference source_field must be 'image'.")
        if self.kind != "source_dataset_record":
            raise DatasetPreparationError(
                "Image reference kind must be 'source_dataset_record'."
            )

    def to_dict(self) -> dict[str, str]:
        return {"kind": self.kind, "source_field": self.source_field, "uri": self.uri}


@dataclass(frozen=True, slots=True)
class ImageDimensions:
    """Positive source-image dimensions."""

    width: int
    height: int

    def __post_init__(self) -> None:
        for name, value in (("width", self.width), ("height", self.height)):
            if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
                raise DatasetPreparationError(f"Image {name} must be a positive integer.")

    def to_dict(self) -> dict[str, int]:
        return {"height": int(self.height), "width": int(self.width)}


@dataclass(frozen=True, slots=True)
class OriginalEntities:
    """Original SROIE Task 3 entity strings."""

    company: str
    address: str
    date: str
    total: str

    def __post_init__(self) -> None:
        for field in ENTITY_FIELDS:
            value = getattr(self, field)
            if not isinstance(value, str) or not value.strip():
                raise DatasetPreparationError(f"Original entity '{field}' must be non-empty.")

    @classmethod
    def from_mapping(cls, entities: Mapping[str, Any]) -> OriginalEntities:
        """Validate and retain all original entity values."""

        missing = set(ENTITY_FIELDS).difference(entities)
        if missing:
            raise DatasetPreparationError(
                f"Missing original entities: {', '.join(sorted(missing))}."
            )
        return cls(**{field: entities[field] for field in ENTITY_FIELDS})

    def to_dict(self) -> dict[str, str]:
        return {field: getattr(self, field) for field in ENTITY_FIELDS}


@dataclass(frozen=True, slots=True)
class RecordProvenance:
    """Stable provenance needed to reconstruct a processed receipt."""

    dataset_repository: str
    source_revision: str
    source_split: str
    source_document_id: str
    primary_ocr: str = "sroie_provided"

    def to_dict(self) -> dict[str, str]:
        return {
            "dataset_repository": self.dataset_repository,
            "primary_ocr": self.primary_ocr,
            "source_document_id": self.source_document_id,
            "source_revision": self.source_revision,
            "source_split": self.source_split,
        }


@dataclass(frozen=True, slots=True)
class ProcessedRecord:
    """Persistable source-coordinate, word-level record for later processing."""

    document_id: str
    source_split: str
    image: ImageReference
    image_dimensions: ImageDimensions
    original_entities: OriginalEntities
    words: tuple[LexicalWord, ...]
    bio_labels: tuple[str, ...]
    alignment_audit: tuple[FieldAlignment, ...]
    provenance: RecordProvenance
    source_revision: str
    preprocessing_version: str
    preprocessing_fingerprint: str

    def __post_init__(self) -> None:
        validate_processed_record(self)

    def to_dict(self) -> dict[str, object]:
        """Return the stable serialized processed-record schema."""

        return {
            "alignment_audit": [alignment.to_dict() for alignment in self.alignment_audit],
            "bio_labels": list(self.bio_labels),
            "document_id": self.document_id,
            "image": self.image.to_dict(),
            "image_dimensions": self.image_dimensions.to_dict(),
            "original_entities": self.original_entities.to_dict(),
            "preprocessing": {
                "fingerprint": self.preprocessing_fingerprint,
                "version": self.preprocessing_version,
            },
            "provenance": self.provenance.to_dict(),
            "source_revision": self.source_revision,
            "source_split": self.source_split,
            "words": [word.to_dict() for word in self.words],
        }


@dataclass(frozen=True, slots=True)
class PreparedDataset:
    """In-memory deterministic records, split assignment, and manifest."""

    records: tuple[ProcessedRecord, ...]
    splits: SplitAssignment
    fingerprint: str
    manifest: Mapping[str, Any]
    output_root: Path

    def records_for(self, split: str) -> tuple[ProcessedRecord, ...]:
        """Return records in deterministic document-ID order for one split."""

        identifiers = set(self.splits.ids_for(split))
        return tuple(record for record in self.records if record.document_id in identifiers)


def validate_processed_record(record: ProcessedRecord) -> None:
    """Validate all cross-field invariants in one processed record."""

    if not isinstance(record.document_id, str) or not record.document_id.strip():
        raise DatasetPreparationError("Processed document_id must be non-empty.")
    if record.source_split not in {SOURCE_TRAIN, SOURCE_TEST}:
        raise DatasetPreparationError(
            f"Processed source_split must be train or test, got '{record.source_split}'."
        )
    if not isinstance(record.image, ImageReference):
        raise DatasetPreparationError("Processed image must be an ImageReference.")
    if not isinstance(record.image_dimensions, ImageDimensions):
        raise DatasetPreparationError("Processed image_dimensions must be ImageDimensions.")
    if not isinstance(record.original_entities, OriginalEntities):
        raise DatasetPreparationError("Processed original_entities must be OriginalEntities.")
    if not record.words:
        raise DatasetPreparationError("Processed words must not be empty.")
    if len(record.words) != len(record.bio_labels):
        raise DatasetPreparationError("Processed words and BIO labels must have equal lengths.")
    for index, word in enumerate(record.words):
        if not isinstance(word, LexicalWord) or word.index != index:
            raise DatasetPreparationError(
                "Processed lexical words must be typed and consecutively indexed."
            )
    unknown_labels = set(record.bio_labels).difference(BIO_LABELS)
    if unknown_labels:
        raise DatasetPreparationError(
            f"Processed record contains unknown BIO labels: {sorted(unknown_labels)}."
        )
    if not all(isinstance(alignment, FieldAlignment) for alignment in record.alignment_audit):
        raise DatasetPreparationError("Processed alignment audits must be FieldAlignment values.")
    if tuple(alignment.field for alignment in record.alignment_audit) != ENTITY_FIELDS:
        raise DatasetPreparationError(
            "Processed alignment audit must contain company, address, date, and total in order."
        )
    if not isinstance(record.provenance, RecordProvenance):
        raise DatasetPreparationError("Processed provenance must be RecordProvenance.")
    if (
        record.provenance.source_document_id != record.document_id
        or record.provenance.source_split != record.source_split
        or record.provenance.source_revision != record.source_revision
    ):
        raise DatasetPreparationError("Processed provenance disagrees with source identity.")
    if record.source_revision != validate_immutable_revision(record.source_revision):
        raise DatasetPreparationError("Processed source revision is not canonical.")
    if (
        not isinstance(record.preprocessing_version, str)
        or not record.preprocessing_version.strip()
    ):
        raise DatasetPreparationError("Processed preprocessing version must be non-empty.")
    if not _is_sha256(record.preprocessing_fingerprint):
        raise DatasetPreparationError(
            "Processed preprocessing fingerprint must be a lowercase SHA-256 digest."
        )


def compute_deterministic_fingerprint(inputs: Mapping[str, Any]) -> str:
    """Hash canonical stable inputs while recursively excluding volatile times."""

    if not isinstance(inputs, Mapping) or not inputs:
        raise DatasetPreparationError("Fingerprint inputs must be a non-empty mapping.")
    stable = _canonicalize(inputs, exclude_volatile=True)
    encoded = json.dumps(
        stable,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return sha256(encoded).hexdigest()


def prepare_dataset(
    source_dataset: Mapping[str, Any],
    settings: PreparationSettings,
) -> PreparedDataset:
    """Validate, split, preprocess, and describe an immutable source dataset."""

    if not isinstance(source_dataset, Mapping):
        raise DatasetPreparationError("Source dataset must be a mapping of splits.")
    source_splits = set(source_dataset)
    if source_splits != {SOURCE_TRAIN, SOURCE_TEST}:
        raise DatasetPreparationError(
            "Source dataset must contain exactly train and test splits; "
            f"got {sorted(source_splits)}."
        )
    source_dataset = apply_exclusions(source_dataset, settings.excluded_records)
    inventory_dataset(source_dataset)
    raw_by_id: dict[str, tuple[str, Mapping[str, Any]]] = {}
    documents: list[SourceDocument] = []
    for source_split in (SOURCE_TRAIN, SOURCE_TEST):
        for record in source_dataset[source_split]:
            if not isinstance(record, Mapping):
                raise DatasetPreparationError("Source record must be a mapping.")
            document_id = record["key"]
            if document_id in raw_by_id:
                raise DatasetPreparationError(f"Duplicate document ID '{document_id}'.")
            # Decoded images are never used here and would not fit in memory.
            retained = {name: value for name, value in record.items() if name != "image"}
            raw_by_id[document_id] = (source_split, retained)
            documents.append(SourceDocument(document_id, source_split))

    splits = generate_document_splits(
        documents,
        validation_ratio=settings.validation_ratio,
        seed=settings.split_seed,
        strategy=settings.split_strategy,
    )
    fingerprint_inputs = _fingerprint_inputs(settings, documents)
    fingerprint = compute_deterministic_fingerprint(fingerprint_inputs)

    derived_by_id = {
        document_id: split
        for split in DERIVED_SPLITS
        for document_id in splits.ids_for(split)
    }
    record_order = {
        document_id: (DERIVED_SPLITS.index(split), document_id)
        for document_id, split in derived_by_id.items()
    }
    records: list[ProcessedRecord] = []
    for document_id in sorted(raw_by_id, key=record_order.__getitem__):
        source_split, raw_record = raw_by_id[document_id]
        records.append(
            _build_processed_record(
                raw_record,
                document_id=document_id,
                source_split=source_split,
                settings=settings,
                fingerprint=fingerprint,
            )
        )

    output_root = settings.processed_root / settings.source_revision / fingerprint
    immutable_records = tuple(records)
    manifest = _build_preparation_manifest(
        settings=settings,
        splits=splits,
        fingerprint=fingerprint,
        fingerprint_inputs=fingerprint_inputs,
        records=immutable_records,
    )
    return PreparedDataset(
        records=immutable_records,
        splits=splits,
        fingerprint=fingerprint,
        manifest=manifest,
        output_root=output_root,
    )


def write_prepared_dataset(prepared: PreparedDataset) -> Path:
    """Atomically persist deterministic JSONL records and reviewable manifests."""

    root = prepared.output_root
    records_root = root / "records"
    manifests_root = root / "manifests"
    records_root.mkdir(parents=True, exist_ok=True)
    manifests_root.mkdir(parents=True, exist_ok=True)

    for split in DERIVED_SPLITS:
        records = prepared.records_for(split)
        record_text = "".join(_compact_json(record.to_dict()) + "\n" for record in records)
        _write_text_atomic(records_root / f"{split}.jsonl", record_text)
        split_metadata = prepared.manifest["splits"][split]
        split_manifest = {
            "dataset": prepared.manifest["dataset"],
            "fingerprint": prepared.fingerprint,
            "preparation_version": prepared.manifest["preparation"]["version"],
            "split": split,
            **split_metadata,
        }
        _write_text_atomic(
            manifests_root / f"{split}.json",
            _pretty_json(split_manifest),
        )
    _write_text_atomic(root / "manifest.json", _pretty_json(prepared.manifest))
    return root / "manifest.json"


def _build_processed_record(
    raw_record: Mapping[str, Any],
    *,
    document_id: str,
    source_split: str,
    settings: PreparationSettings,
    fingerprint: str,
) -> ProcessedRecord:
    processed = preprocess_sroie_record(raw_record)
    image_size = raw_record["image_size"]
    entities = raw_record["entities"]
    if not isinstance(image_size, Mapping) or not isinstance(entities, Mapping):
        raise DatasetPreparationError("Validated source image_size/entities changed unexpectedly.")
    provenance = RecordProvenance(
        dataset_repository=settings.dataset_repository,
        source_revision=settings.source_revision,
        source_split=source_split,
        source_document_id=document_id,
    )
    return ProcessedRecord(
        document_id=document_id,
        source_split=source_split,
        image=ImageReference(
            uri=_source_image_uri(
                settings.dataset_repository,
                settings.source_revision,
                source_split,
                document_id,
            )
        ),
        image_dimensions=ImageDimensions(
            width=image_size["width"],
            height=image_size["height"],
        ),
        original_entities=OriginalEntities.from_mapping(entities),
        words=processed.words,
        bio_labels=processed.labels,
        alignment_audit=processed.alignments,
        provenance=provenance,
        source_revision=settings.source_revision,
        preprocessing_version=settings.preprocessing_version,
        preprocessing_fingerprint=fingerprint,
    )


def _fingerprint_inputs(
    settings: PreparationSettings,
    documents: Sequence[SourceDocument],
) -> dict[str, Any]:
    source_membership = {
        source_split: sorted(
            document.document_id
            for document in documents
            if document.source_split == source_split
        )
        for source_split in (SOURCE_TRAIN, SOURCE_TEST)
    }
    dataset_inputs: dict[str, Any] = {
        "repository": settings.dataset_repository,
        "excluded_records": [item.to_dict() for item in settings.excluded_records],
        "revision": settings.source_revision,
        "source_membership": source_membership,
    }
    if settings.ocr_source is not None:
        dataset_inputs["ocr_source"] = settings.ocr_source.to_dict()
    return {
        "dataset": dataset_inputs,
        "preparation": {
            "bio_labels": list(BIO_LABELS),
            "preprocessing": dict(settings.preprocessing_config),
            "preprocessing_version": settings.preprocessing_version,
            "schema_version": settings.schema_version,
            "version": settings.preparation_version,
        },
        "split": {
            "seed": settings.split_seed,
            "strategy": settings.split_strategy,
            "validation_ratio": settings.validation_ratio,
        },
    }


def _build_preparation_manifest(
    *,
    settings: PreparationSettings,
    splits: SplitAssignment,
    fingerprint: str,
    fingerprint_inputs: Mapping[str, Any],
    records: tuple[ProcessedRecord, ...],
) -> dict[str, Any]:
    split_metadata: dict[str, Any] = {}
    for split in DERIVED_SPLITS:
        identifiers = splits.ids_for(split)
        identifier_set = set(identifiers)
        split_metadata[split] = {
            "count": len(identifiers),
            "document_ids": list(identifiers),
            "manifest_file": f"manifests/{split}.json",
            "ocr_text_source": _ocr_text_source(settings, split),
            "records_file": f"records/{split}.jsonl",
            "source_split": SOURCE_TEST if split == "test" else SOURCE_TRAIN,
            "statistics": _alignment_statistics(
                tuple(record for record in records if record.document_id in identifier_set)
            ),
        }

    return {
        "dataset": {
            "repository": settings.dataset_repository,
            "revision": settings.source_revision,
        },
        "fingerprint": fingerprint,
        "fingerprint_inputs": _canonicalize(fingerprint_inputs, exclude_volatile=True),
        "manifest_version": 1,
        "preparation": {
            "preprocessing_version": settings.preprocessing_version,
            "schema_version": settings.schema_version,
            "version": settings.preparation_version,
        },
        "reproducibility": {
            "fingerprint_algorithm": "sha256-canonical-json",
            "held_out_test_policy": "preserve_source_test",
            "ordering": "derived_split_then_document_id",
            "timestamp_fields_in_fingerprint": False,
            "tool": {"name": "invoice-ai", "version": __version__},
        },
        "split": {
            "seed": splits.seed,
            "strategy": splits.strategy,
            "validation_ratio": splits.validation_ratio,
        },
        "splits": split_metadata,
        "statistics": _alignment_statistics(records),
    }


def _ocr_text_source(settings: PreparationSettings, split: str) -> str:
    source_split = SOURCE_TEST if split == "test" else SOURCE_TRAIN
    if settings.ocr_source is not None and settings.ocr_source.split == source_split:
        return OCR_SOURCE_KIND
    return "dataset_words"


def _alignment_statistics(records: Sequence[ProcessedRecord]) -> dict[str, Any]:
    field_counts = {
        field: {status.value: 0 for status in AlignmentStatus} for field in ENTITY_FIELDS
    }
    total_status_counts = {status.value: 0 for status in AlignmentStatus}
    labeled_spans = dict.fromkeys(ENTITY_FIELDS, 0)
    labeled_fields = dict.fromkeys(ENTITY_FIELDS, 0)
    word_count = 0
    labeled_word_count = 0
    records_with_all_fields_matched = 0
    for record in records:
        statuses = []
        word_count += len(record.words)
        labeled_word_count += sum(label != "O" for label in record.bio_labels)
        for field in ENTITY_FIELDS:
            spans = sum(label == f"B-{field.upper()}" for label in record.bio_labels)
            labeled_spans[field] += spans
            labeled_fields[field] += spans > 0
        for alignment in record.alignment_audit:
            status = alignment.status.value
            statuses.append(alignment.status)
            field_counts[alignment.field][status] += 1
            total_status_counts[status] += 1
        records_with_all_fields_matched += all(
            status is AlignmentStatus.MATCHED for status in statuses
        )
    return {
        "alignment_by_field": field_counts,
        "alignment_status_counts": total_status_counts,
        "labeled_field_count": sum(labeled_fields.values()),
        "labeled_field_ratio": (
            sum(labeled_fields.values()) / (len(records) * len(ENTITY_FIELDS))
            if records
            else 0.0
        ),
        "labeled_fields_by_field": labeled_fields,
        "labeled_spans_by_field": labeled_spans,
        "labeled_word_count": labeled_word_count,
        "labeled_word_ratio": labeled_word_count / word_count if word_count else 0.0,
        "matched_field_count": total_status_counts[AlignmentStatus.MATCHED.value],
        "matched_field_ratio": (
            total_status_counts[AlignmentStatus.MATCHED.value] / (len(records) * len(ENTITY_FIELDS))
            if records
            else 0.0
        ),
        "record_count": len(records),
        "records_with_all_fields_matched": records_with_all_fields_matched,
        "word_count": word_count,
    }


def _canonicalize(value: Any, *, exclude_volatile: bool) -> Any:
    if isinstance(value, Mapping):
        return {
            str(key): _canonicalize(item, exclude_volatile=exclude_volatile)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
            if not (
                exclude_volatile
                and isinstance(key, str)
                and key.casefold() in VOLATILE_FINGERPRINT_KEYS
            )
        }
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_canonicalize(item, exclude_volatile=exclude_volatile) for item in value]
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    raise DatasetPreparationError(
        f"Fingerprint/manifest value of type {type(value).__name__} is not JSON-stable."
    )


def _source_image_uri(
    repository: str,
    revision: str,
    source_split: str,
    document_id: str,
) -> str:
    return (
        f"hf-dataset://{quote(repository, safe='/')}@{revision}/"
        f"{source_split}/{quote(document_id, safe='')}/image"
    )


def _is_sha256(value: object) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    return all(character in "0123456789abcdef" for character in value)


def _compact_json(value: Mapping[str, Any]) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def _pretty_json(value: Mapping[str, Any]) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def _write_text_atomic(path: Path, content: str) -> None:
    temporary_path = path.with_suffix(f"{path.suffix}.tmp")
    temporary_path.write_text(content, encoding="utf-8")
    temporary_path.replace(path)
