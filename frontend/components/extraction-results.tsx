import { FieldCard } from '@/components/field-card'
import { FIELD_KEYS, type Entities, type FieldKey, type InferenceResult, type RunStatus } from '@/lib/invoice'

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

      {status === 'running' && (
        <p role="status" className="rounded-lg border border-dashed p-4 text-sm text-muted-foreground">
          Reading the invoice...
        </p>
      )}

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
