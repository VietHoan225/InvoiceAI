# Inference & Raw-Image OCR

Milestone 9 provides an end-to-end inference pipeline that transforms arbitrary raw invoice scans and photos into structured JSON entities and bounding box visualizations.

## Pipeline Architecture

```text
Raw Image (.jpg, .png)
  │
  ▼
OCR Adapter (PaddleOCR / Tesseract / Mock)
  │
  ▼
Reading Order Sorting (Line Clustering top-left -> bottom-right)
  │
  ▼
Inference Encoding (Bounding box 0-1000 scaling, 512 max length, 128 stride overflow)
  │
  ▼
LayoutLMv3 Model Forward Pass (token probabilities)
  │
  ▼
BIO Decoding & Span Extraction (averaged first-subword probabilities across overlapping windows)
  │
  ▼
Entity Selection (company, address, date, total)
  │
  ▼
Structured JSON & Visualization (annotated image with colored boxes)
```

## Modular Components (`src/invoice_ai/inference/`)

```text
src/invoice_ai/inference/
├── __init__.py           # Public API: InvoicePredictor, load_predictor, visualize_prediction
├── errors.py             # InferenceError, OcrEngineError, InferenceValidationError
├── ocr/                  # Pluggable OCR adapter layer
│   ├── base.py           # Protocol OcrEngine, dataclass OcrResult
│   ├── reading_order.py  # Line-clustering reading order sorting (anti-jitter)
│   ├── mock.py           # MockOcrEngine (deterministic, CPU-only, offline)
│   ├── tesseract.py      # TesseractOcrEngine (lightweight open-source adapter)
│   ├── paddle.py         # PaddleOcrEngine (high-accuracy deep learning OCR)
│   └── factory.py        # get_ocr_engine(name)
├── encoding.py           # Unannotated image preprocessing + sliding overflow windows
├── pipeline.py           # InvoicePredictor: end-to-end pipeline coordinator
├── server.py             # Lightweight HTTP inference API server (GET /health, POST /extract)
└── visualization.py      # Color-coded bounding box visualization
```

## 1. OCR Adapter Layer

To avoid tight coupling to any single OCR technology, all OCR engines implement the `OcrEngine` protocol:

```python
class OcrEngine(Protocol):
    def extract(self, image: Image.Image) -> OcrResult:
        ...
```

### Supported Engines

| Engine | Name | Best For | Requirements |
| :--- | :--- | :--- | :--- |
| `MockOcrEngine` | `"mock"` | Unit tests, CI, offline validation | None (built-in) |
| `TesseractOcrEngine` | `"tesseract"` | Lightweight CPU extraction | `tesseract-ocr`, `pytesseract` |
| `PaddleOcrEngine` | `"paddle"` | Production, receipts, photos | `paddlepaddle`, `paddleocr` |

### Line Clustering Reading Order

Raw OCR boxes often suffer from minor vertical jitter (e.g. y0=102 vs y0=100 on the same line). The `sort_reading_order` function groups words whose vertical overlap exceeds `line_threshold` (default 50%) into coherent text lines, sorting lines top-to-bottom and words within each line left-to-right.

### Writing a Custom OCR Adapter

You can easily plug in any custom OCR engine (e.g., EasyOCR, Google Cloud Vision, AWS Textract):

```python
from PIL import Image
from invoice_ai.inference.ocr.base import Box, OcrEngine, OcrResult
from invoice_ai.inference.ocr.reading_order import sort_ocr_result

class MyCustomOcrEngine:
    def extract(self, image: Image.Image) -> OcrResult:
        words: list[str] = [...]
        boxes: list[Box] = [...]  # (x0, y0, x1, y1) in image pixels
        result = OcrResult(words=tuple(words), boxes=tuple(boxes))
        return sort_ocr_result(result)
```

## 2. Unannotated Encoding & Sliding Overflow Windows

Because raw images do not contain ground-truth labels:
- Coordinates are normalized to LayoutLMv3's `[0, 1000]` coordinate space.
- Sliding overflow windows (`max_length=512`, `stride=128`) are constructed when documents exceed 512 tokens.
- `source_word_indices` are preserved to trace subwords back to their source OCR word.
- First-subwords receive a dummy label (`0`), while continuation subwords and special tokens are assigned `IGNORE_INDEX` (`-100`).

## 3. Structured Prediction Output

The pipeline returns an `InferenceResult` object with clean JSON serialization:

```json
{
  "entities": {
    "company": "AEON CO. (M) BHD",
    "address": "3RD FLR, AEON TAMAN MALURI SC",
    "date": "14/03/2018",
    "total": "21.50"
  },
  "confidence": {
    "company": 0.985,
    "address": 0.942,
    "date": 0.998,
    "total": 0.961
  },
  "spans": [
    {
      "field": "company",
      "score": 0.985,
      "text": "AEON CO. (M) BHD",
      "word_start": 0,
      "word_end": 4
    }
  ],
  "ocr_word_count": 85
}
```

## 4. Bounding Box Visualization

`visualize_prediction` draws distinct bounding boxes and tags on the image:
- 🟢 **Green**: `company`
- 🟡 **Amber/Yellow**: `address`
- 🔵 **Blue**: `date`
- 🔴 **Red**: `total`

## CLI Usage

```bash
# Predict from a raw image and print JSON to stdout
invoice-ai predict \
  --model artifacts/exported/baseline-t4 \
  --image sample_receipt.jpg \
  --ocr paddle

# Predict and save both JSON and visual bounding box overlay
invoice-ai predict \
  --model artifacts/exported/baseline-t4 \
  --image sample_receipt.jpg \
  --ocr paddle \
  --output-json result.json \
  --visualize output_annotated.jpg
```

## Python API Usage

```python
from invoice_ai.inference import load_predictor, visualize_prediction

# Load predictor from exported artifact
predictor = load_predictor(
    "artifacts/exported/baseline-t4",
    ocr_engine_name="paddle",  # or "tesseract", "mock"
    device="cuda",             # or "cpu"
)

# Run end-to-end prediction
result = predictor.predict("sample_receipt.jpg")

print("Company:", result.entities["company"])
print("Total:", result.entities["total"])

# Generate visual overlay
annotated_img = visualize_prediction(
    "sample_receipt.jpg",
    result,
    save_path="output_annotated.jpg",
)
```

## HTTP Inference Server & Web Frontend

Start the built-in Python HTTP server to serve `POST /extract` and `GET /health` for the Next.js frontend in `frontend/`:

```bash
invoice-ai serve --host 127.0.0.1 --port 8000 --model artifacts/exported/baseline-t4
```

Or launch both backend and frontend together using `./scripts/dev.sh`.

