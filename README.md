# InvoiceAI

InvoiceAI is a document information extraction project targeting SROIE Task 3.
It will fine-tune `microsoft/layoutlmv3-base` to extract company, address, date,
and total values from receipt images using text, layout, and visual features.

The project is currently at **Milestone 9: inference & raw-image OCR**. Validated
T4/CPU profiles, dynamic multimodal collation, Trainer orchestration, checkpoint
provenance, exact resume checks, `invoice-ai evaluate` (span and exact-match
field metrics), `invoice-ai export` (self-contained model packaging with
LayoutLMv3 processor, tokenizer, and metadata), and `invoice-ai predict`
(end-to-end inference from raw invoice images with pluggable OCR adapters and
bounding box visualization) are implemented.

## Approved baseline

- Task: SROIE Task 3 Key Information Extraction
- Dataset: `jsdnrs/ICDAR2019-SROIE` at an immutable revision
- Model: `microsoft/layoutlmv3-base`
- Formulation: token classification with nine BIO labels
- Primary OCR: SROIE-provided words and bounding boxes
- Maximum sequence length: 512 with overflow windows
- Colab T4 batch: 2 per device, 8 accumulation steps, effective batch 16
- Precision: FP16; gradient checkpointing disabled unless memory requires it
- Primary metric: reconstructed field-level exact-match F1

The pinned source revisions and full baseline values live in
[`configs/base.yaml`](configs/base.yaml).

## Repository layout

```text
configs/             Versioned project and experiment configuration
docs/                Architecture and development documentation
frontend/            Next.js web workbench for interactive invoice extraction
requirements/        Environment installation entry points
scripts/             Development helper scripts (one-command BE + FE launcher)
src/invoice_ai/      Importable application and data-acquisition package
tests/               CPU-only unit and integration tests
```

Future `data/` and `artifacts/` directories are intentionally ignored by Git.
They must never contain committed datasets or model outputs.

## Development setup

Python 3.10 or newer is required.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements/dev.txt
```

The current Colab foundation can be installed with:

```bash
python -m pip install -r requirements/colab.txt
```

The processor dependency is part of the base package. Install the optional
PyTorch and Accelerate-backed modeling dependency when model construction or
training is needed:

```bash
python -m pip install -e '.[modeling]'
```

The Colab requirements include this extra. Exact accelerator-specific locks
remain deferred until the training stack is validated on Colab T4.

## Commands

```bash
invoice-ai --help
invoice-ai --version
invoice-ai data acquire --config configs/base.yaml --dry-run
invoice-ai data prepare --config configs/base.yaml
invoice-ai train --config configs/baseline_t4.yaml --dry-run
invoice-ai train --config configs/debug_cpu.yaml --dry-run
invoice-ai export --help
invoice-ai predict --help
invoice-ai serve --help
python -m invoice_ai --help
python -m pytest
python -m ruff check .
```

### Web Frontend + Inference Server

Start both the Python inference server (`invoice-ai serve`) and the Next.js frontend (`frontend/`) with a single command:

```bash
./scripts/dev.sh
```

Or run them separately:

```bash
# Terminal 1: Python inference API (requires torch + OCR engine, e.g. conda env `invoiceai`)
conda run --no-capture-output -n invoiceai python -m invoice_ai.cli serve --host 127.0.0.1 --port 8000 --model artifacts/exported/baseline-t4

# Terminal 2: Next.js web UI (falls back to demo mode automatically if backend is offline)
cd frontend && npm run dev
```

Remove `--dry-run` to download the pinned dataset revision, validate every
record, inventory the actual splits, and write an ignored provenance manifest.
The prepare command reloads that immutable source revision, creates a
document-level train/validation partition while preserving the source test
split, and writes fingerprinted JSONL records and manifests under the ignored
`data/processed/` tree. Remove `--dry-run` from a training command only in an
environment with the modeling extra installed and the hardware required by its
profile. Score a checkpoint with `invoice-ai evaluate` (see `docs/evaluation.md`),
export standalone deployment artifacts with `invoice-ai export` (see
`docs/export.md`), and run end-to-end inference on raw invoice images with
`invoice-ai predict` (see `docs/inference.md`).

## Data and artifacts

Do not commit SROIE data, Hugging Face caches, model weights, checkpoints,
predictions, experiment logs, or generated reports. The root `.gitignore`
contains explicit exclusions for these categories.

## Documentation

- [`docs/architecture.md`](docs/architecture.md) defines component boundaries.
- [`docs/development.md`](docs/development.md) defines local and Colab-oriented
  development practices.
- [`docs/data.md`](docs/data.md) defines acquisition, validation, provenance,
  OCR normalization, strict alignment, BIO labels, deterministic splits,
  processed-record manifests, and local data handling.
- [`docs/modeling.md`](docs/modeling.md) defines coordinate scaling,
  processor/tokenizer behavior, overflow provenance, label alignment, and the
  model factory boundary.
- [`docs/training.md`](docs/training.md) defines training profiles, collation,
  provenance, output safety, and exact checkpoint resume.
- [`docs/evaluation.md`](docs/evaluation.md) defines word-level decoding,
  entity span F1, and exact-match field F1 metrics.
- [`docs/export.md`](docs/export.md) defines standardized checkpoint export,
  packaging LayoutLMv3 processor, tokenizer, and metadata for standalone serving.
