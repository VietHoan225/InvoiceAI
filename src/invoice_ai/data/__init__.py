"""Dataset acquisition, validation, and word-level preprocessing APIs."""

from invoice_ai.data.alignment import AlignmentStatus, FieldAlignment
from invoice_ai.data.download import AcquisitionResult, DatasetSource, acquire_dataset
from invoice_ai.data.preprocessing import BIO_LABELS, ProcessedSroieRecord, preprocess_sroie_record
from invoice_ai.data.schema import DatasetInventory, SchemaValidationError
from invoice_ai.data.sroie import LexicalWord, OcrNormalizationError

__all__ = [
    "AcquisitionResult",
    "AlignmentStatus",
    "BIO_LABELS",
    "DatasetInventory",
    "DatasetSource",
    "FieldAlignment",
    "LexicalWord",
    "OcrNormalizationError",
    "ProcessedSroieRecord",
    "SchemaValidationError",
    "acquire_dataset",
    "preprocess_sroie_record",
]
