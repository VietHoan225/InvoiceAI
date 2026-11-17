# CLAUDE.md

## Project scope

InvoiceAI fine-tunes `microsoft/layoutlmv3-base` for SROIE Task 3 key information extraction. The model is a nine-label BIO token classifier for company, address, date, and total fields.

## Repository rules

- Keep reusable logic in `src/invoice_ai/`.
- Keep configuration in `configs/` and thin execution wrappers in `scripts/` or `notebooks/` when those are introduced.
- Do not put business logic in notebooks.
- Do not commit datasets, model weights, checkpoints, predictions, caches, logs, secrets, or generated artifacts.
- Use the SROIE-provided OCR words and bounding boxes for the primary benchmark. Raw-image OCR must remain behind a separate adapter.
- Pin external model and dataset revisions in configuration.
- Keep CPU-only unit tests independent of network access and external datasets.
- Do not introduce services, databases, Docker, or user interfaces without an approved project requirement.
- Work on the main branch unless the user explicitly approves another branch.

## Development conventions

- Target Python 3.10 or newer.
- Add type hints to public functions.
- Use `pathlib.Path` for filesystem paths.
- Use the standard `logging` package instead of `print` in library code.
- Fail explicitly on invalid configuration or malformed data.
- Prefer small modules with one clear responsibility.
- Add or update tests with each behavior change.
- Run `python -m pytest`, `python -m ruff check .`, and the relevant CLI smoke checks before handing off a change (the `/verify` skill does this).

## Milestone boundaries

Implement only the active milestone. Dataset acquisition, raw schema validation, deterministic OCR splitting, entity alignment audits, word-level BIO labels, persisted processed records, dataset splitting, leakage checks, fingerprints, and split manifests are available. Coordinate scaling, processor/tokenizer integration, modeling, training, checkpoint evaluation (span and exact-match field metrics), standardized checkpoint export, and end-to-end inference with pluggable raw-image OCR adapters (mock, tesseract, paddle) are available.

## Claude Code specifics

- Use the project virtualenv: `source .venv/bin/activate` (there is no global `python`), or call `.venv/bin/python -m ...` directly.
- Commits: use the `/commit` skill.
- Tests must stay CPU-only, offline, and free of the SROIE dataset and model weights. Inject fakes instead of downloading.
- Personal notes such as `LEARNING_PATH.md` are gitignored; do not stage them.

## Layout

- `src/invoice_ai/data/` — acquisition, schema, alignment, BIO labels, splits
- `src/invoice_ai/modeling/` — labels, processor, model loader
- `src/invoice_ai/training/` — config, collator, callbacks, runner
- `src/invoice_ai/evaluation/` — decoding, metrics, checkpoint evaluation runner
- `src/invoice_ai/export/` — standardized checkpoint export, metadata packaging, artifact loader
- `src/invoice_ai/inference/` — pluggable OCR adapters, unannotated encoding, prediction pipeline, visualization
- `configs/` — `base.yaml`, `baseline_t4.yaml`, `debug_cpu.yaml`
- `docs/` — per-area documentation; update with behavior changes
