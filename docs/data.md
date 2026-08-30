# SROIE data acquisition

## Source contract

The operational source is `jsdnrs/ICDAR2019-SROIE`. The repository and a full
40-character immutable commit SHA are required in `configs/base.yaml`. Moving
revisions such as `main`, `master`, and abbreviated commit IDs are rejected
before any directory is created or network request is attempted.

## Commands

Validate configuration and inspect the destination without downloading:

```bash
invoice-ai data acquire --config configs/base.yaml --dry-run
```

Acquire the configured revision:

```bash
invoice-ai data acquire --config configs/base.yaml
```

The full command loads the pinned revision through Hugging Face Datasets,
validates every raw record, inventories the actual loaded splits, and writes a
manifest. Published example counts are never treated as validation constants.

## Local layout

```text
data/raw/sroie/<revision>/
├── cache/            Hugging Face dataset cache
└── manifest.json     Project-generated provenance and inventory
```

The entire `data/` tree is ignored by Git. Do not force-add any part of it.

## Raw schema validation

Each loaded record must contain:

- `image`
- non-empty `key`
- positive `image_size.width` and `image_size.height`
- `entities` containing non-empty company, address, date, and total strings
- non-empty `words`
- one four-coordinate integer bounding box per word

This milestone validates the acquired raw contract only. It does not split OCR
regions, align entities, generate BIO labels, normalize coordinates, or create
train/validation splits.

## Manifest

The manifest records:

- dataset repository and pinned revision
- UTC acquisition timestamp
- actual split and total example counts
- observed feature schema for each split
- validation contract and status
- InvoiceAI tool version
- SHA-256 digest of the stable inventory/provenance content

Manifest formatting and all non-time content are deterministic for the same
validated source. Raw Hugging Face cache files are not re-hashed because their
internal storage is managed by the library and can be large.
