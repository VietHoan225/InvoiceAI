'use client'

import { useCallback, useEffect, useMemo, useState } from 'react'
import { CandidateSpans } from '@/components/candidate-spans'
import { DocumentViewer } from '@/components/document-viewer'
import { ExtractionResults } from '@/components/extraction-results'
import { ResultJson } from '@/components/result-json'
import { ResultTabs } from '@/components/result-tabs'
import { RunSettings } from '@/components/run-settings'
import {
  ACCEPTED_IMAGE_TYPES,
  ALL_FIELDS_VISIBLE,
  EMPTY_ENTITIES,
  FIELD_KEYS,
  MAX_IMAGE_BYTES,
  type Device,
  type Entities,
  type FieldKey,
  type FieldVisibility,
  type Highlight,
  type InferenceResult,
  type OcrEngine,
  type OcrWord,
  type Picks,
  type RunStatus,
  type SampleInvoice,
} from '@/lib/invoice'

type InvoiceSource = {
  file: File
  previewUrl: string
}

const NO_WORDS: OcrWord[] = []

function findInitialPick(result: InferenceResult, field: FieldKey): number | undefined {
  const index = result.spans.findIndex(span => span.field === field && span.text === result.entities[field])
  return index === -1 ? undefined : index
}

function buildInitialPicks(result: InferenceResult): Picks {
  const picks: Picks = {}
  for (const field of FIELD_KEYS) {
    const index = findInitialPick(result, field)
    if (index !== undefined) picks[field] = index
  }
  return picks
}

export function InvoiceWorkbench() {
  const [source, setSource] = useState<InvoiceSource | null>(null)
  const [ocrEngine, setOcrEngine] = useState<OcrEngine>('paddle')
  const [device, setDevice] = useState<Device>('cpu')
  const [status, setStatus] = useState<RunStatus>('idle')
  const [result, setResult] = useState<InferenceResult | null>(null)
  const [values, setValues] = useState<Entities>(EMPTY_ENTITIES)
  const [picks, setPicks] = useState<Picks>({})
  const [activeField, setActiveField] = useState<FieldKey | null>(null)
  const [showWords, setShowWords] = useState(false)
  const [visibleFields, setVisibleFields] = useState<FieldVisibility>(ALL_FIELDS_VISIBLE)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    if (!source) return
    const { previewUrl } = source
    return () => URL.revokeObjectURL(previewUrl)
  }, [source])

  const chooseFile = useCallback((file: File) => {
    if (!ACCEPTED_IMAGE_TYPES.includes(file.type)) {
      setError('Use a PNG, JPEG, or WebP image.')
      return
    }
    if (file.size > MAX_IMAGE_BYTES) {
      setError('Images must be 10 MB or smaller.')
      return
    }
    setError(null)
    setSource({ file, previewUrl: URL.createObjectURL(file) })
    setResult(null)
    setStatus('idle')
    setActiveField(null)
  }, [])

  useEffect(() => {
    function handlePaste(event: ClipboardEvent) {
      const image = Array.from(event.clipboardData?.files ?? []).find(file => file.type.startsWith('image/'))
      if (!image) return
      event.preventDefault()
      chooseFile(image)
    }
    window.addEventListener('paste', handlePaste)
    return () => window.removeEventListener('paste', handlePaste)
  }, [chooseFile])

  async function chooseSample(sample: SampleInvoice) {
    setError(null)
    const response = await fetch(sample.src)
    if (!response.ok) {
      setError(`Could not load ${sample.label}.`)
      return
    }
    const blob = await response.blob()
    chooseFile(new File([blob], sample.fileName, { type: blob.type }))
  }

  async function runExtraction() {
    if (!source) return
    setStatus('running')
    setError(null)

    const body = new FormData()
    body.append('image', source.file)
    body.append('ocr_engine', ocrEngine)
    body.append('device', device)

    try {
      const response = await fetch('/api/extract', { method: 'POST', body })
      const payload = (await response.json().catch(() => ({}))) as Partial<InferenceResult> & { error?: string }
      if (!response.ok) {
        throw new Error(payload.error ?? `Extraction failed (${response.status}).`)
      }
      const inference = payload as InferenceResult
      setResult(inference)
      setValues(inference.entities)
      setPicks(buildInitialPicks(inference))
      setStatus('done')
    } catch (caught) {
      setStatus('error')
      setError(caught instanceof Error ? caught.message : 'Extraction failed. Try again.')
    }
  }

  function clearAll() {
    setSource(null)
    setResult(null)
    setStatus('idle')
    setError(null)
    setValues(EMPTY_ENTITIES)
    setPicks({})
    setActiveField(null)
  }

  function pickCandidate(field: FieldKey, index: number) {
    const span = result?.spans[index]
    if (!span) return
    setValues(current => ({ ...current, [field]: span.text }))
    setPicks(current => ({ ...current, [field]: index }))
  }

  function editField(field: FieldKey, text: string) {
    setValues(current => ({ ...current, [field]: text.trim() === '' ? null : text }))
    setPicks(current => {
      const next = { ...current }
      delete next[field]
      return next
    })
  }

  function resetField(field: FieldKey) {
    if (!result) return
    setValues(current => ({ ...current, [field]: result.entities[field] }))
    setPicks(current => {
      const next = { ...current }
      delete next[field]
      const index = findInitialPick(result, field)
      if (index !== undefined) next[field] = index
      return next
    })
  }

  function toggleField(field: FieldKey) {
    setVisibleFields(current => ({ ...current, [field]: !current[field] }))
  }

  const highlights = useMemo<Highlight[]>(
    () => result?.spans.map((span, index) => ({ span, index, isPicked: picks[span.field] === index })) ?? [],
    [result, picks],
  )

  const payload = useMemo(
    () =>
      result
        ? {
            entities: values,
            confidence: result.confidence,
            spans: result.spans,
            ocr_word_count: result.ocr_word_count,
          }
        : null,
    [result, values],
  )

  return (
    <main className="min-h-screen bg-background text-foreground">
      <header className="border-b">
        <div className="mx-auto max-w-7xl px-4 py-5 sm:px-6">
          <h1 className="text-xl font-semibold tracking-tight">InvoiceAI</h1>
          <p className="text-sm text-muted-foreground">
            Extract the company, address, date, and total from invoice and receipt images.
          </p>
        </div>
      </header>

      {result?.mode === 'demo' && (
        <div role="status" className="border-b bg-muted/50">
          <p className="mx-auto max-w-7xl px-4 py-2 text-sm text-muted-foreground sm:px-6">
            Demo mode: the extraction backend is not connected, so these values are sample data and do not reflect
            the uploaded image.
          </p>
        </div>
      )}

      <div className="mx-auto grid max-w-7xl gap-6 px-4 py-6 sm:px-6 lg:grid-cols-[minmax(0,1fr)_minmax(0,26rem)] lg:items-start">
        <div className="flex min-w-0 flex-col gap-6">
          <RunSettings
            hasSource={source !== null}
            hasResult={result !== null}
            ocrEngine={ocrEngine}
            device={device}
            status={status}
            error={error}
            onSampleSelect={sample => void chooseSample(sample)}
            onOcrEngineChange={setOcrEngine}
            onDeviceChange={setDevice}
            onRun={() => void runExtraction()}
            onClear={clearAll}
          />

          <DocumentViewer
            previewUrl={source?.previewUrl ?? null}
            words={result?.words ?? NO_WORDS}
            highlights={highlights}
            activeField={activeField}
            showWords={showWords}
            visibleFields={visibleFields}
            isRunning={status === 'running'}
            onFileSelect={chooseFile}
            onShowWordsChange={setShowWords}
            onToggleField={toggleField}
          />
        </div>

        <div className="min-w-0 lg:sticky lg:top-6 lg:max-h-[calc(100vh-3rem)] lg:overflow-y-auto">
          <ResultTabs
            candidateCount={result?.spans.length ?? 0}
            fields={
              <ExtractionResults
                result={result}
                status={status}
                values={values}
                activeField={activeField}
                onActiveFieldChange={setActiveField}
                onEdit={editField}
                onReset={resetField}
              />
            }
            candidates={
              <CandidateSpans
                result={result}
                picks={picks}
                activeField={activeField}
                onActiveFieldChange={setActiveField}
                onPick={pickCandidate}
              />
            }
            json={<ResultJson payload={payload} />}
          />
        </div>
      </div>
    </main>
  )
}
