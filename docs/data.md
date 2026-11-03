# SROIE data acquisition, word-level preprocessing, and manifests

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

Prepare deterministic word-level records and split manifests:

```bash
invoice-ai data prepare --config configs/base.yaml
```

The full command loads the pinned revision through Hugging Face Datasets,
validates every raw record, inventories the actual loaded splits, and writes a
manifest. Published example counts are never treated as validation constants.

## Local layout

```text
data/raw/sroie/<revision>/
├── cache/            Hugging Face dataset cache
├── ocr/<revision>/   Original OCR box files at a pinned commit (see below)
└── manifest.json     Project-generated provenance and inventory

data/processed/sroie/<revision>/<fingerprint>/
├── manifest.json
├── manifests/
│   ├── train.json
│   ├── validation.json
│   └── test.json
└── records/
    ├── train.jsonl
    ├── validation.jsonl
    └── test.jsonl
```

The entire `data/` tree is ignored by Git. Do not force-add any part of it.

## Intact OCR text

The Hugging Face copy keeps only the text before the first comma of every OCR line
(its converter splits each `x1,y1,...,x4,y4,text` line on every comma and keeps one
piece). Addresses almost always contain commas, so they were cut and only about 6% could
be aligned. The original box files keep the whole line, and the text is everything after
the eighth comma.

`data.ocr_source` in the configuration pins those files:

```yaml
ocr_source:
  kind: sroie_task1_box_files
  repository: https://github.com/zzzDavid/ICDAR-2019-SROIE.git
  revision: <40-character commit SHA>
  box_directory: data/box
  split: train
```

`invoice-ai data acquire` fetches only `box_directory` at that commit with a sparse
`git` checkout and reuses it afterwards. `data prepare` and `train` then replace the
`words` of the configured split with the intact text, after proving that both sources
describe the same lines:

- the number of files equals the number of records, in order
- every record has the same number of lines, and **every box is identical**
- the text before the first comma may differ on at most 1% of the lines. A few lines
  differ because the sources fixed different typos; they are logged and counted as
  `text_differences`. More differences mean the files were paired with wrong receipts.

Any failure stops the run. The OCR revision, a digest of the file contents, and
`text_differences` are part of the preparation fingerprint, and each split manifest
records its `ocr_text_source` (`sroie_task1_box_files` or `dataset_words`).

Only the train split has files in this mirror. The test split still uses the truncated
dataset words and is marked `dataset_words`; it is not used for training. Resolve a source
for the test OCR before the evaluation milestone, because address answers cannot be
reproduced from truncated text.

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

The audit status is unchanged by the labeling policy (`ambiguous_policy:
label_all_occurrences`, preprocessing version `lexical-bio-v2`):

- A `matched` or `ambiguous` field labels **every** occurrence: the first word of each
  occurrence is `B-` and the rest `I-`. Receipts often print the same amount or date more
  than once (`TOTAL 9.00`, `CASH 9.00`), and all of those strings equal the answer.
- An `unmatched` field leaves its words as `O`; the audit still records it, so it is
  never represented only by those `O` labels.
- Uniquely matched fields that overlap cause an `AlignmentConflictError` instead of
  arbitrary label assignment.
- An extra occurrence of an `ambiguous` field that would reuse words already labeled by
  a uniquely matched field, or by an earlier occurrence (field order, then reading
  order), is skipped without an error.

Labeling every occurrence adds noise: some occurrences are only equal in value, such as
a cash line. A receipt can therefore have several `B-TOTAL` spans, and extraction from
model predictions must reduce them to one string. On the pinned train split about 22% of
receipts have four or more `B-TOTAL` spans.

## Word-level BIO output

Output labels use exactly:

`O`, `B-COMPANY`, `I-COMPANY`, `B-ADDRESS`, `I-ADDRESS`, `B-DATE`,
`I-DATE`, `B-TOTAL`, and `I-TOTAL`.

`preprocess_sroie_record` returns immutable lexical words, one label per word,
and four field audits. It performs no dataset persistence. The standalone
preprocessing API handles an empty paired OCR sequence by returning empty labels
and four unmatched audits, although Milestone 2 acquisition validation rejects
empty OCR in source datasets.

## Deterministic split policy

The immutable source `test` split is copied exactly to the derived held-out
test membership. Only source `train` receipts participate in train/validation
assignment. Membership is checked as two invariants:

- derived train and validation are disjoint and together equal source train
- derived test equals source test exactly and is disjoint from both

Within source train, each document ID receives a SHA-256 rank derived from the
configured integer seed and its ID. Validation receives the first configured
fraction of that ranking, with at least one document retained in each derived
split. IDs and emitted records are sorted, so source iteration order does not
affect output.

The current processed records do not provide a normalized, quality-controlled
vendor identifier. Inferring groups from the company target could be unreliable
and would couple splitting to target alignment quality. Milestone 4 therefore
uses the documented `seeded_document` baseline. Vendor-grouped splitting should
replace it only after a separately audited grouping key is available.

The held-out test split is for final evaluation only. It must not be used for
configuration, threshold, preprocessing, or model-selection decisions.

## Processed-record contract

Each JSONL record contains:

- document ID and original source split
- a stable URI referencing the image field in the pinned source record
- source image width and height
- original company, address, date, and total entities
- lexical words, source-coordinate boxes, and source-region provenance
- one of the nine BIO labels for each lexical word
- all four alignment audits, including unresolved and ambiguous status
- dataset repository, source revision, source record identity, and OCR provenance
- preprocessing version and dataset/preprocessing fingerprint

The records intentionally reference rather than copy source images. A later
processor stage can resolve the pinned source record from that provenance.

## Fingerprints, manifests, and statistics

The SHA-256 fingerprint covers the dataset repository and immutable revision,
sorted source train/test membership, preparation/schema/preprocessing versions,
preprocessing configuration, validation ratio, split strategy, and split seed.
Mappings are canonicalized before hashing. Known timestamp fields are
recursively excluded, and generated manifests contain no timestamp, so the same
stable inputs produce byte-identical records and manifests.

The top-level manifest and each split manifest report the fingerprint, source
dataset, preparation version, source/derived split relationship, document IDs,
record counts, record paths, alignment status counts by field and overall,
labeled-word totals, all-fields-matched record totals, and how many fields and how many
spans received labels (`labeled_fields_by_field`, `labeled_spans_by_field`,
`labeled_field_ratio`). `matched_field_ratio` counts unique matches only, so
`labeled_field_ratio` is the number that shows label coverage. These files are
review metadata, not tracked source artifacts.

Milestone 5 consumes this record contract without changing the persisted files.
It scales boxes to `[0, 1000]`, tokenizes supplied OCR words, aligns labels to
first subwords, and retains source-word provenance across overflow windows.
Training, evaluation, inference, and raw-image OCR remain outside the current
implemented boundary.
