# LayoutLMv3 integration

## Milestone 5 boundary

Milestone 5 converts one validated `ProcessedRecord` and its resolved source
image into in-memory inputs for `LayoutLMv3ForTokenClassification`. It also
provides pinned processor and model factories. It does not persist tokenized
records or implement collation, training, metrics, checkpointing, or inference.

The primary path always receives SROIE-provided words and boxes. Internal OCR is
disabled and raw-image OCR remains a separate future adapter.

## Configuration contract

`LayoutLMv3Settings.from_config` validates all processor/model inputs before a
Hub loader is called:

- model ID is exactly `microsoft/layoutlmv3-base`
- model revision is a full immutable 40-character commit hash
- formulation is `token_classification`
- `apply_ocr` is false
- maximum sequence length is 512
- overflow is enabled with a stride in `[0, 512)`
- padding is false, `longest`, or `max_length`
- labels exactly match the approved nine-label BIO vocabulary and order

The base configuration uses stride 128 and no eager padding. Milestone 6
dynamically pads token IDs, masks, optional token types, boxes, and labels while
stacking image tensors separately.

## Coordinate normalization

Processed records retain integer boxes in source-image coordinates. Each axis
is clamped to the source image and scaled independently using integer floor
division:

```text
x_layout = clamp(x_source, 0, image_width) * 1000 // image_width
y_layout = clamp(y_source, 0, image_height) * 1000 // image_height
```

The resulting ordered boxes are validated to stay within `[0, 1000]`. Images
must exactly match the dimensions recorded during preprocessing; mismatches
fail before tokenization.

## Token and label alignment

The processor must expose a fast tokenizer so every encoded token can be mapped
back to its source word ID. The processor receives the resolved image, supplied
OCR words, normalized word boxes, truncation, maximum length, stride, overflow,
and offset mapping settings.

Only the first subword of each source word receives its integer BIO label.
Continuation subwords, special tokens, and padding receive `-100`, PyTorch's
ignored classification target. A source word repeated in an overlapping window
is labeled in each window where its first subword is present. Encoding fails if
any source word is dropped or never retains a label-bearing first subword.

Each `ModelInputWindow` contains only model inputs plus separate metadata:

- stable document ID and deterministic zero-based window index
- processor `overflow_to_sample_mapping`
- one source word ID or `None` per token
- sorted source word IDs covered by the window

Metadata is deliberately excluded from `model_inputs()` so it cannot be passed
accidentally to the Transformers forward method. It remains available for later
document-level reconstruction and overlap reconciliation.

## Model contract

The model factories always configure nine output labels and the shared
`label2id`/`id2label` mappings. Loading uses the configured immutable model
revision and supports `local_files_only=True` for offline environments. No test
downloads the processor, tokenizer, configuration, or weights.
