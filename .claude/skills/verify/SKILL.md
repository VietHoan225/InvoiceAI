---
name: verify
description: Run InvoiceAI's required handoff checks (pytest, ruff, CLI smoke checks) and report results faithfully. Use before handing off or committing a change.
disable-model-invocation: true
---

Run from the repository root using the project virtualenv, and report each
result as pass/fail with the relevant output. Do not claim success for a step
that failed or was skipped.

```bash
source .venv/bin/activate
python -m pytest
python -m ruff check .
invoice-ai --help
invoice-ai data acquire --config configs/base.yaml --dry-run
invoice-ai data prepare --help
invoice-ai train --config configs/baseline_t4.yaml --dry-run
invoice-ai train --config configs/debug_cpu.yaml --dry-run
python -m invoice_ai --version
```

If a check fails, diagnose the cause before proposing a fix. Do not weaken or
skip tests to get a green result.
