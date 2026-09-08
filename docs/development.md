# Development

## Local setup

From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements/dev.txt
```

Run the foundation checks with:

```bash
python -m pytest
python -m ruff check .
invoice-ai --help
invoice-ai data acquire --config configs/base.yaml --dry-run
invoice-ai data prepare --help
python -m invoice_ai --version
```

Tests must run on CPU, without network access, without the SROIE dataset, and
without downloaded model weights. Dataset tests use injected loaders and
synthetic records. Milestone 5 processor tests use fake fast-tokenizer outputs,
and model-loader tests replace the Transformers loader at the package boundary.

## Configuration

`configs/base.yaml` records approved project defaults and immutable external
revisions. Future experiment files should override the smallest possible set of
values and every run should preserve its fully resolved configuration.

The overflow stride is provisionally 128 tokens. It must be validated from
sequence and entity coverage statistics during preprocessing work.

## Dependency policy

`pyproject.toml` is the package dependency source. The requirement files provide
simple development and Colab installation entry points. Transformers is a base
dependency for processor/configuration integration; PyTorch is in the optional
`modeling` extra and is included by `requirements/colab.txt`. This keeps the
local CPU test environment from downloading accelerator runtimes. Exact ML
dependency locks will be generated only after the PyTorch, Transformers,
Datasets, and CUDA combination has been tested on Colab T4.

## Git workflow

Use the main branch for the current single-developer workflow. Do not commit
generated data or artifacts, and do not create another branch without explicit
approval.
