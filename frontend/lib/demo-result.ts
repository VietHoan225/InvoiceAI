import type { BoundingBox, Device, InferenceResult, OcrEngine, OcrWord } from '@/lib/invoice'

// Word boxes are authored in pixels of the 896x1200 sample receipt, then normalized.
const SAMPLE_WIDTH = 896
const SAMPLE_HEIGHT = 1200

type ReceiptLine = {
  text: string
  x0: number
  x1: number
  y0: number
  y1: number
}

const RECEIPT_LINES: ReceiptLine[] = [
  { text: 'MR. DAKGALBI SOLARIS', x0: 205, x1: 692, y0: 188, y1: 234 },
  { text: 'NO. 2, JALAN SOLARIS 5,', x0: 240, x1: 655, y0: 245, y1: 282 },
  { text: '50480 KUALA LUMPUR', x0: 285, x1: 615, y0: 287, y1: 324 },
  { text: 'TEL: 03-6201 2233', x0: 295, x1: 605, y0: 332, y1: 370 },
  { text: 'TAX INVOICE', x0: 335, x1: 560, y0: 418, y1: 456 },
  { text: 'Date: 15/06/2018 12:41', x0: 153, x1: 560, y0: 465, y1: 503 },
  { text: 'BULGOGI SET', x0: 153, x1: 358, y0: 556, y1: 594 },
  { text: '1 x 25.90', x0: 435, x1: 600, y0: 556, y1: 594 },
  { text: '25.90', x0: 655, x1: 750, y0: 556, y1: 594 },
  { text: 'KIMCHI JJIGAE', x0: 153, x1: 397, y0: 604, y1: 642 },
  { text: '1 x 15.33', x0: 435, x1: 600, y0: 604, y1: 642 },
  { text: '15.33', x0: 655, x1: 750, y0: 604, y1: 642 },
  { text: 'SUBTOTAL', x0: 153, x1: 300, y0: 700, y1: 737 },
  { text: '41.23', x0: 655, x1: 750, y0: 700, y1: 737 },
  { text: 'GST 6%', x0: 153, x1: 265, y0: 748, y1: 785 },
  { text: '2.47', x0: 680, x1: 750, y0: 748, y1: 785 },
  { text: 'TOTAL', x0: 153, x1: 296, y0: 795, y1: 843 },
  { text: '43.70', x0: 612, x1: 752, y0: 795, y1: 843 },
  { text: 'CASH', x0: 153, x1: 228, y0: 860, y1: 895 },
  { text: '50.00', x0: 660, x1: 752, y0: 860, y1: 895 },
  { text: 'CHANGE', x0: 153, x1: 265, y0: 905, y1: 940 },
  { text: '6.30', x0: 680, x1: 752, y0: 905, y1: 940 },
  { text: 'THANK YOU', x0: 370, x1: 537, y0: 1000, y1: 1040 },
]

function normalizeBox(x0: number, y0: number, x1: number, y1: number): BoundingBox {
  return [x0 / SAMPLE_WIDTH, y0 / SAMPLE_HEIGHT, x1 / SAMPLE_WIDTH, y1 / SAMPLE_HEIGHT]
}

// Splits a line into words by character count, which approximates monospaced receipt text.
function layoutWords(lines: ReceiptLine[]): OcrWord[] {
  const words: OcrWord[] = []
  for (const line of lines) {
    const tokens = line.text.split(' ')
    const units = tokens.reduce((sum, token) => sum + token.length, 0) + (tokens.length - 1)
    const unitWidth = (line.x1 - line.x0) / units
    let cursor = line.x0
    for (const token of tokens) {
      const width = token.length * unitWidth
      words.push({
        index: words.length,
        text: token,
        box: normalizeBox(cursor, line.y0, cursor + width, line.y1),
      })
      cursor += width + unitWidth
    }
  }
  return words
}

function range(start: number, end: number): number[] {
  return Array.from({ length: end - start }, (_, offset) => start + offset)
}

export function buildDemoResult({ ocrEngine, device }: { ocrEngine: OcrEngine; device: Device }): InferenceResult {
  const words = layoutWords(RECEIPT_LINES)

  return {
    mode: 'demo',
    ocr_engine: ocrEngine,
    device,
    entities: {
      company: 'MR. DAKGALBI SOLARIS',
      address: 'NO. 2, JALAN SOLARIS 5, 50480 KUALA LUMPUR',
      date: '15/06/2018',
      total: '43.70',
    },
    confidence: {
      company: 0.982,
      address: 0.941,
      date: 0.996,
      total: 0.915,
    },
    spans: [
      { field: 'company', text: 'MR. DAKGALBI SOLARIS', score: 0.982, word_indices: range(0, 3) },
      {
        field: 'address',
        text: 'NO. 2, JALAN SOLARIS 5, 50480 KUALA LUMPUR',
        score: 0.941,
        word_indices: range(3, 11),
      },
      { field: 'date', text: '15/06/2018', score: 0.996, word_indices: [17] },
      { field: 'total', text: '43.70', score: 0.915, word_indices: [37] },
      { field: 'total', text: '41.23', score: 0.12, word_indices: [32] },
    ],
    words,
    ocr_word_count: words.length,
  }
}
