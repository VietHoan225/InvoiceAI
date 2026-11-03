# Training

## Milestone 6 boundary

Milestone 6 fine-tunes the pinned LayoutLMv3 token classifier from the
deterministic word-level BIO records introduced in earlier milestones. It adds
validated training profiles, dynamic multimodal collation, Trainer
orchestration, epoch validation loss, checkpoint provenance, and exact
checkpoint resume.

Document-level field reconstruction, field exact-match metrics, held-out test
evaluation, standardized checkpoint export, and inference remain later
milestones. The source test split is never passed to Trainer.

## Profiles

`configs/baseline_t4.yaml` is the approved single-T4 baseline:

- train batch size 2 per device
- 8 gradient accumulation steps
- global effective batch size 16
- FP16 enabled and BF16 disabled
- linear learning-rate schedule with a 0.1 warmup ratio
- epoch evaluation and checkpoint saves
- 10 training epochs
- seed 42 with full determinism enabled

`configs/debug_cpu.yaml` is a one-epoch CPU smoke profile with batch size 1
and two accumulation steps. It verifies the execution path but is not a
benchmark configuration. `configs/base.yaml` carries the same approved T4
defaults as the baseline profile.

The configured `effective_batch_size` must equal:

```text
per_device_train_batch_size × WORLD_SIZE × gradient_accumulation_steps
```

At runtime, `WORLD_SIZE` overrides the configured world size and the equality
is revalidated. The T4 profile also requires FP16, forbids BF16, and fails
before data loading if CUDA or a Tesla T4 is unavailable.

## Training data

`train` prepares its own data from the profile's `data` section, so every profile must
carry the same `excluded_records` and `ocr_source` as `configs/base.yaml`. Those values
feed the preprocessing fingerprint stored in `run_metadata.json`, so a resume against
different data is refused. The first run fetches the pinned OCR box files with `git`
(see `docs/data.md`) and needs network access.

## Commands

Validate a profile without loading the dataset, processor, model, or PyTorch
weights:

```bash
invoice-ai train --config configs/baseline_t4.yaml --dry-run
invoice-ai train --config configs/debug_cpu.yaml --dry-run
```

Run the baseline after installing the modeling dependencies:

```bash
invoice-ai train --config configs/baseline_t4.yaml
```

Resume one explicit checkpoint:

```bash
invoice-ai train \
  --config configs/baseline_t4.yaml \
  --resume-from-checkpoint artifacts/training/baseline-t4/checkpoint-120
```

A new run refuses a non-empty output directory. Resume paths must be direct
`checkpoint-N` children of the configured output directory and must contain
Trainer state.

## Dynamic collation

Milestone 5 windows remain in memory and retain variable token lengths. The
training collator asks the fast tokenizer to pad text fields to the longest
window in a batch, then applies the same left/right padding to bounding boxes
and labels. Padding boxes are `[0, 0, 0, 0]`; padding labels are `-100`.
Fixed-size image tensors are stacked separately so they are never passed
through tokenizer padding.

Only model inputs enter Trainer. Overflow provenance remains outside the model
batch for later document-level reconstruction.

## Reproducibility and resume

Every run root and each Trainer checkpoint receive:

- `resolved_config.json`, including the runtime-resolved world size and
  effective batch size
- `run_metadata.json`, including immutable dataset/model revisions,
  preprocessing fingerprint and version, configuration SHA-256, Git commit and
  dirty state, Python/platform details, and relevant package versions

Resume validates configuration, dataset, Git, model, and training metadata
before passing the checkpoint to Trainer. Environment package versions are
recorded for audit but are not part of the strict resume comparison.

Datasets, caches, run metadata, checkpoints, metrics, and weights stay beneath
Git-ignored output roots and must not be committed.
