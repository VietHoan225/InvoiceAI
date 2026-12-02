'use client'

import { useEffect, useState } from 'react'
import { Check, Loader2 } from 'lucide-react'
import { FieldCard } from '@/components/field-card'
import { FIELD_KEYS, type Entities, type FieldKey, type InferenceResult, type RunStatus } from '@/lib/invoice'
import { cn } from '@/lib/utils'

const SCAN_STAGES = [
  { label: 'Running OCR text detection', afterMs: 0 },
  { label: 'Analyzing 2D layout with LayoutLMv3', afterMs: 1200 },
  { label: 'Decoding company, address, date & total', afterMs: 2800 },
] as const

function ScanningProgress() {
  const [elapsedMs, setElapsedMs] = useState(0)

  useEffect(() => {
    const start = Date.now()
    const timer = window.setInterval(() => {
      setElapsedMs(Date.now() - start)
    }, 100)
    return () => window.clearInterval(timer)
  }, [])

  // Asymptotic progress (0 -> 92%) so it keeps moving smoothly even on cold model loads
  const progressPct = Math.min(92, Math.round(92 * (1 - Math.exp(-elapsedMs / 3500))))
  const currentStageIndex = SCAN_STAGES.reduce(
    (active, stage, index) => (elapsedMs >= stage.afterMs ? index : active),
    0,
  )

  return (
    <div role="status" aria-live="polite" className="flex flex-col gap-3 rounded-lg border bg-muted/30 p-4">
      <div className="flex items-center justify-between gap-2 text-sm">
        <span className="inline-flex items-center gap-2 font-medium">
          <Loader2 aria-hidden="true" className="size-4 animate-spin text-sky-500" />
          Scanning invoice...
        </span>
        <span className="font-mono text-xs text-muted-foreground">{(elapsedMs / 1000).toFixed(1)}s</span>
      </div>

      <div className="h-1.5 w-full overflow-hidden rounded-full bg-muted">
        <div
          className="h-full rounded-full bg-sky-500 transition-[width] duration-150 ease-out"
          style={{ width: `${Math.max(8, progressPct)}%` }}
        />
      </div>

      <ul className="flex flex-col gap-1.5 text-xs">
        {SCAN_STAGES.map((stage, index) => {
          const isDone = index < currentStageIndex
          const isCurrent = index === currentStageIndex
          return (
            <li
              key={stage.label}
              className={cn(
                'flex items-center gap-2',
                isDone || isCurrent ? 'text-foreground' : 'text-muted-foreground/60',
              )}
            >
              {isDone ? (
                <Check aria-hidden="true" className="size-3.5 shrink-0 text-emerald-500" />
              ) : isCurrent ? (
                <Loader2 aria-hidden="true" className="size-3.5 shrink-0 animate-spin text-sky-500" />
              ) : (
                <span aria-hidden="true" className="size-3.5 shrink-0 rounded-full border border-current/30" />
              )}
              <span>{stage.label}</span>
            </li>
          )
        })}
      </ul>
    </div>
  )
}

type ExtractionResultsProps = {
  result: InferenceResult | null
  status: RunStatus
  values: Entities
  activeField: FieldKey | null
  onActiveFieldChange: (field: FieldKey | null) => void
  onEdit: (field: FieldKey, text: string) => void
  onReset: (field: FieldKey) => void
}

export function ExtractionResults({
  result,
  status,
  values,
  activeField,
  onActiveFieldChange,
  onEdit,
  onReset,
}: ExtractionResultsProps) {
  const showFields = result !== null && status !== 'running'

  return (
    <section aria-labelledby="results-heading" className="flex min-w-0 flex-col gap-3">
      <div className="flex items-baseline justify-between gap-2">
        <h2 id="results-heading" className="text-sm font-semibold">
          Extracted fields
        </h2>
        {result && <p className="text-xs text-muted-foreground">{result.ocr_word_count} OCR words</p>}
      </div>

      {status === 'running' && <ScanningProgress />}

      {!result && status !== 'running' && (
        <p className="rounded-lg border border-dashed p-4 text-sm text-muted-foreground">
          Run extraction to review the four fields.
        </p>
      )}

      {showFields &&
        FIELD_KEYS.map(field => (
          <FieldCard
            key={field}
            field={field}
            value={values[field]}
            modelValue={result.entities[field]}
            confidence={result.confidence[field]}
            candidateCount={result.spans.filter(span => span.field === field).length}
            isActive={activeField === field}
            onActivate={() => onActiveFieldChange(field)}
            onDeactivate={() => onActiveFieldChange(null)}
            onEdit={text => onEdit(field, text)}
            onReset={() => onReset(field)}
          />
        ))}
    </section>
  )
}
