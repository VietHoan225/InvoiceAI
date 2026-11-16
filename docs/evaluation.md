# Checkpoint evaluation

`invoice-ai evaluate` scores a trained checkpoint on one prepared split. It reuses the
training configuration, so the data, OCR source, and model revision match training.

```bash
invoice-ai evaluate --config configs/baseline_t4.yaml \
  --checkpoint artifacts/training/baseline-t4/checkpoint-360
```

Options: `--split validation|train|test` (default `validation`), `--output-dir` (under an
ignored output root, default `artifacts/evaluation/<checkpoint>-<split>`), and
`--skip-provenance-check` (see below). The checkpoint directory needs `config.json`,
`model.safetensors`, and `run_metadata.json`.

## What it does

1. Prepares the dataset exactly as `train` does and takes the requested split.
2. Encodes the receipts into model windows and runs the model on GPU when available.
3. Averages the probabilities of each word's first-subword token over its windows and
   takes the most probable label per word.
4. Groups BIO labels into spans (an `I-` after another field starts a new span).
5. Picks one string per field: the string found most often, then the most confident.
   Receipts often print an amount or date several times, so repeated identical strings
   win over a single confident outlier.
6. Writes `metrics.json` and `predictions.jsonl` (both ignored by Git).

## Metrics

The primary metric is `field_exact_match_f1`, as named in `evaluation.primary_metric`.

- **Exact match** (SROIE style): the extracted string must equal the original answer
  after the normalization used for alignment (case, punctuation, and spaces ignored).
  Precision is correct over predicted fields, recall is correct over answers. Reported
  per field with a micro F1 and a macro F1.
- **Ceiling**: `recoverable` counts the answers that exist in the OCR text at all, and
  `recall_of_recoverable` is recall among those. No model can exceed the ceiling.
- **Span F1**: a predicted span counts only if its words equal a gold span exactly. The
  gold spans are the BIO labels derived by alignment, so this measures labeling, not
  the original answers.

## Checkpoint provenance

A checkpoint is accepted only if its `run_metadata.json` records the same preprocessing
fingerprint and the same base model id, revision, and label count as the current
configuration. The validation split is chosen by the preparation settings, so a
checkpoint trained on different preparation may have seen these receipts. A mismatch
stops the run. `--skip-provenance-check` overrides this for smoke tests; the report then
records `provenance.verified: false` and a warning is logged.

## Limits

- The test split currently uses the truncated dataset words. The report records
  `ocr_text_source` and a warning is logged, because address answers cannot be
  recovered from truncated text.
- The validation split is used for the training loss curve. Use it to compare runs, and
  keep the test split for the final number once it has intact OCR text.
- Selecting one string per field is a simple policy and not part of the model.
