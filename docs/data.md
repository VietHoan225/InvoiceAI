# SROIE data acquisition and word-level preprocessing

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

This acquisition step validates the raw contract before Milestone 3
preprocessing. It does not modify source OCR text or boxes and does not create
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

## Word-level OCR normalization

Milestone 3 consumes the SROIE-provided `words` and `bboxes` arrays directly.
Each box is validated as a non-negative, ordered, axis-aligned
`[x0, y0, x1, y1]` value and retained in source-image coordinates. LayoutLMv3
`[0, 1000]` scaling is intentionally deferred.

Regions are ordered deterministically by top edge, left edge, bottom edge, right
edge, and original region index. A region is split on one or more whitespace
characters. Each lexical word receives a horizontal sub-box whose boundaries
are integer character-span proportions of the source box. The lexical record
retains the source region index, original region text and box, and character
span.

## Strict entity alignment

The baseline matcher applies the same transformation to entity values and OCR
words:

1. Unicode NFKC normalization
2. Unicode-aware case folding
3. removal of every non-alphanumeric character

The matcher searches the resulting OCR character stream for complete
lexical-word-boundary matches. Matches may span words and source regions.
Whitespace and punctuation differences therefore do not prevent a strict
match, but substrings inside a lexical word are rejected. No fuzzy matching or
field-specific heuristics are implemented.

Each of `company`, `address`, `date`, and `total` produces an audit entry
with the original and normalized entity, method name, status, and every
candidate word span:

- `matched`: exactly one candidate
- `unmatched`: no candidates
- `ambiguous`: multiple candidates

Only uniquely matched spans receive labels. Unmatched and ambiguous fields leave
their OCR words as `O` while remaining explicit in the attached audit; they are
never represented only by those `O` labels. Uniquely matched fields that
overlap cause an `AlignmentConflictError` instead of arbitrary label
assignment.

## Word-level BIO output

Output labels use exactly:

`O`, `B-COMPANY`, `I-COMPANY`, `B-ADDRESS`, `I-ADDRESS`, `B-DATE`,
`I-DATE`, `B-TOTAL`, and `I-TOTAL`.

`preprocess_sroie_record` returns immutable lexical words, one label per word,
and four field audits. It performs no dataset persistence. The standalone
preprocessing API handles an empty paired OCR sequence by returning empty labels
and four unmatched audits, although Milestone 2 acquisition validation rejects
empty OCR in source datasets.

Split generation, box scaling, tokenization, subword alignment, overflow
windows, model/processor loading, training, evaluation, inference, and raw-image
OCR remain outside this milestone.
