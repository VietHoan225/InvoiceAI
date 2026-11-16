# Standardized Checkpoint Export

Milestone 8 standardizes model artifact packaging so trained checkpoints can be
deployed or used for downstream inference without dependencies on training state
or network access.

## Purpose and Boundaries

Hugging Face Trainer checkpoint directories contain runtime training state
(`optimizer.pt`, `scheduler.pt`, `trainer_state.json`, etc.) that are unnecessary
for inference and inflate artifact sizes. Furthermore, checkpoint folders often omit
the processor and tokenizer files needed to encode input images and bounding boxes.

The export module extracts clean model weights, populates the complete nine-label
contract (`id2label` and `label2id`) directly in `config.json`, exports the pinned
`LayoutLMv3Processor` and fast tokenizer, and generates an `export_metadata.json`
manifest capturing model provenance, training hyperparameters, evaluation metrics,
and inference defaults.

Raw-image OCR and inference execution remain deferred to Milestone 9.

## Exported Artifact Layout

An exported artifact directory is fully self-contained:

```text
artifacts/exported/<model-name>/
├── config.json                 Standard Hugging Face model configuration with 9 BIO labels
├── export_metadata.json        Provenance, training hyperparameters, evaluation metrics, and defaults
├── model.safetensors           Optimized model weights (approx. 479 MB)
├── preprocessor_config.json    Image normalization, resize (224x224), and rescale settings
├── processor_config.json       LayoutLMv3Processor configuration with apply_ocr=false
├── tokenizer.json              Fast subword tokenizer vocabulary and merges
└── tokenizer_config.json       Tokenizer configuration and special tokens
```

## CLI Usage

```bash
# Validate checkpoint and preview export files without writing to disk
invoice-ai export \
  --config configs/baseline_t4.yaml \
  --checkpoint artifacts/training/baseline-t4/checkpoint-360 \
  --output-dir artifacts/exported/baseline-t4 \
  --metrics artifacts/evaluation/checkpoint-360-validation/metrics.json \
  --dry-run

# Perform full export
invoice-ai export \
  --config configs/baseline_t4.yaml \
  --checkpoint artifacts/training/baseline-t4/checkpoint-360 \
  --output-dir artifacts/exported/baseline-t4 \
  --metrics artifacts/evaluation/checkpoint-360-validation/metrics.json
```

Use `--force` to overwrite an existing non-empty output directory.

## Metadata Manifest (`export_metadata.json`)

The manifest contains:
- `metadata_version`: Schema version (currently 1).
- `exported_at`: ISO 8601 UTC timestamp.
- `package`: Package name and version (`invoice-ai 0.1.0`).
- `model`: Model ID, pinned 40-character commit revision, formulation, number of labels, and label mappings.
- `source_checkpoint`: Directory path and name of the source checkpoint.
- `training`: Git commit SHA, environment packages (torch, transformers, datasets), dataset fingerprint, and hyperparameters.
- `evaluation`: Evaluated split, primary metric (`field_exact_match_f1`), per-field exact-match metrics, and span metrics.
- `inference_defaults`: Default sequence length (512), sliding window stride (128), coordinate bounding box range (0–1000), reading order, and entity fields.

## Python API

```python
from invoice_ai.export import export_checkpoint, load_exported_model

# Export a checkpoint programmatically
result = export_checkpoint(
    config=config_dict,
    checkpoint="artifacts/training/baseline-t4/checkpoint-360",
    output_dir="artifacts/exported/baseline-t4",
    metrics_path="artifacts/evaluation/checkpoint-360-validation/metrics.json",
)

# Load the exported artifact for inference
artifact = load_exported_model(
    "artifacts/exported/baseline-t4",
    load_weights=True,  # Set False on CPU environments without PyTorch
)
model = artifact.model
processor = artifact.processor
metadata = artifact.metadata
```

