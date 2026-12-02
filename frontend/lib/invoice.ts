export const FIELD_KEYS = ['company', 'address', 'date', 'total'] as const

export type FieldKey = (typeof FIELD_KEYS)[number]

export const OCR_ENGINES = ['paddle', 'tesseract', 'mock'] as const
export type OcrEngine = (typeof OCR_ENGINES)[number]

export const OCR_ENGINE_LABELS: Record<OcrEngine, string> = {
  paddle: 'PaddleOCR',
  tesseract: 'Tesseract',
  mock: 'Mock (no OCR)',
}

export const DEVICES = ['cpu', 'cuda'] as const
export type Device = (typeof DEVICES)[number]

export const DEVICE_LABELS: Record<Device, string> = {
  cpu: 'CPU',
  cuda: 'CUDA GPU',
}

// [x0, y0, x1, y1] normalized to 0..1 of the image width and height
export type BoundingBox = [number, number, number, number]

export type OcrWord = {
  index: number
  text: string
  box: BoundingBox
}

export type Span = {
  field: FieldKey
  text: string
  score: number
  word_indices: number[]
}

export type Entities = Record<FieldKey, string | null>
export type Confidence = Record<FieldKey, number | null>

export type InferenceResult = {
  mode: 'live' | 'demo'
  ocr_engine: OcrEngine
  device: Device
  entities: Entities
  confidence: Confidence
  spans: Span[]
  words: OcrWord[]
  ocr_word_count: number
}

export type RunStatus = 'idle' | 'running' | 'done' | 'error'

// Index into `result.spans` chosen as the source of each field's value
export type Picks = Partial<Record<FieldKey, number>>

export type Highlight = {
  span: Span
  index: number
  isPicked: boolean
}

export type SampleInvoice = {
  label: string
  fileName: string
  src: string
}

export const SAMPLE_INVOICES: SampleInvoice[] = [
  {
    label: 'SROIE receipt 1',
    fileName: 'sroie_receipt_1.png',
    src: '/samples/sroie_receipt_1.png',
  },
  {
    label: 'SROIE receipt 2',
    fileName: 'sroie_receipt_2.jpg',
    src: '/samples/sroie_receipt_2.jpg',
  },
  {
    label: 'Vietnam invoice',
    fileName: 'vietnam_invoice.jpg',
    src: '/samples/vietnam_invoice.jpg',
  },
]

export const ACCEPTED_IMAGE_TYPES: readonly string[] = ['image/png', 'image/jpeg', 'image/webp']
export const MAX_IMAGE_BYTES = 10 * 1024 * 1024

export const EMPTY_ENTITIES: Entities = {
  company: null,
  address: null,
  date: null,
  total: null,
}

export type FieldVisibility = Record<FieldKey, boolean>

export const ALL_FIELDS_VISIBLE: FieldVisibility = {
  company: true,
  address: true,
  date: true,
  total: true,
}

export const FIELD_META: Record<FieldKey, { label: string; swatch: string; stroke: string; fill: string }> = {
  company: {
    label: 'Company',
    swatch: 'bg-sky-500',
    stroke: 'stroke-sky-600 dark:stroke-sky-400',
    fill: 'fill-sky-500/25',
  },
  address: {
    label: 'Address',
    swatch: 'bg-violet-500',
    stroke: 'stroke-violet-600 dark:stroke-violet-400',
    fill: 'fill-violet-500/25',
  },
  date: {
    label: 'Date',
    swatch: 'bg-amber-500',
    stroke: 'stroke-amber-600 dark:stroke-amber-400',
    fill: 'fill-amber-500/25',
  },
  total: {
    label: 'Total',
    swatch: 'bg-emerald-500',
    stroke: 'stroke-emerald-600 dark:stroke-emerald-400',
    fill: 'fill-emerald-500/25',
  },
}

export type ConfidenceLevel = 'high' | 'medium' | 'low'

export function getConfidenceLevel(score: number): ConfidenceLevel {
  if (score >= 0.9) return 'high'
  if (score >= 0.7) return 'medium'
  return 'low'
}

export function formatPercent(score: number): string {
  return `${Math.round(score * 100)}%`
}
