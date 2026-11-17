# Architecture

## Objective

InvoiceAI will solve SROIE Task 3 as nine-label BIO token classification using
`microsoft/layoutlmv3-base`. The primary benchmark consumes OCR supplied with
SROIE; raw-image inference will use a separate OCR adapter.

## Boundaries

The planned components are:

```text
dataset acquisition
  -> deterministic preprocessing and label alignment
  -> leakage-safe split manifests and processed records
  -> LayoutLMv3 processor
  -> token-classification model
  -> training and validation
  -> reconstructed field evaluation
  -> checkpoint export
  -> inference with an OCR adapter
```

Reusable behavior belongs under `src/invoice_ai/`. Configuration belongs under
`configs/`. Future scripts and notebooks must orchestrate package APIs rather
than duplicate them.

## Artifact boundary

Source code, configuration, tests, and documentation are versioned. Dataset
material, model weights, processed examples, checkpoints, logs, predictions,
and reports are generated artifacts and remain outside Git.

## Implemented boundary

Milestones 1 through 6 provide the project foundation, immutable dataset
acquisition and validation, deterministic lexical OCR conversion, strict entity
alignment audits, word-level BIO labels, leakage-safe document splits, stable
fingerprints, ignored processed-record manifests, source-coordinate scaling,
LayoutLMv3 processor integration, overflow-window provenance, subword label
alignment, the nine-label token-classification model factory, dynamic
multimodal collation, reproducible Trainer profiles, validation loss,
checkpoint provenance, and exact resume checks. Milestone 7 adds checkpoint
evaluation: word-level decoding, entity-span F1, and exact-match field F1
(`docs/evaluation.md`). Milestone 8 adds standardized checkpoint export: packaging
clean model weights, the LayoutLMv3 processor and fast tokenizer, and provenance
metadata manifests for standalone deployment (`docs/export.md`). Milestone 9
adds end-to-end inference and raw-image OCR: pluggable OCR adapters
(`MockOcrEngine`, `TesseractOcrEngine`, `PaddleOcrEngine`), reading-order sorting
with line clustering, unannotated encoding with sliding overflow windows,
the `InvoicePredictor` coordinator, bounding box visualization, and the
`invoice-ai predict` CLI command (`docs/inference.md`).

Model input windows stay in memory; they are not a new persisted dataset format.
