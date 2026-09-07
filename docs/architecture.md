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

Milestones 1 through 4 provide the project foundation, immutable dataset
acquisition and validation, deterministic lexical OCR conversion, strict entity
alignment audits, word-level BIO labels, leakage-safe document splits, stable
fingerprints, and ignored processed-record manifests. Coordinate scaling,
processors, models, training, evaluation, and inference do not exist yet.
