import {
  FIELD_KEYS,
  FIELD_META,
  formatPercent,
  type FieldKey,
  type InferenceResult,
  type Picks,
} from '@/lib/invoice'
import { cn } from '@/lib/utils'

type CandidateSpansProps = {
  result: InferenceResult | null
  picks: Picks
  activeField: FieldKey | null
  onActiveFieldChange: (field: FieldKey | null) => void
  onPick: (field: FieldKey, index: number) => void
}

export function CandidateSpans({
  result,
  picks,
  activeField,
  onActiveFieldChange,
  onPick,
}: CandidateSpansProps) {
  if (!result) {
    return (
      <p className="rounded-lg border border-dashed p-4 text-sm text-muted-foreground">
        Candidate spans appear after extraction.
      </p>
    )
  }

  return (
    <section aria-label="Candidate spans by field" className="flex flex-col gap-5">
      <p className="text-sm text-muted-foreground">
        Every span the model considered, grouped by field. Select one to use it as the field value.
      </p>

      {FIELD_KEYS.map(field => {
        const meta = FIELD_META[field]
        const candidates = result.spans
          .map((span, index) => ({ span, index }))
          .filter(candidate => candidate.span.field === field)
        const isActive = activeField === field

        return (
          <div
            key={field}
            onMouseEnter={() => onActiveFieldChange(field)}
            onMouseLeave={() => onActiveFieldChange(null)}
            onFocus={() => onActiveFieldChange(field)}
            onBlur={() => onActiveFieldChange(null)}
            className={cn('flex flex-col gap-2 rounded-lg transition-shadow', isActive && 'ring-2 ring-ring/50')}
          >
            <h3 className="flex items-center gap-2 text-sm font-medium">
              <span aria-hidden="true" className={cn('size-2.5 rounded-full', meta.swatch)} />
              {meta.label}
              <span className="text-xs font-normal text-muted-foreground">
                {candidates.length} {candidates.length === 1 ? 'span' : 'spans'}
              </span>
            </h3>

            {candidates.length === 0 ? (
              <p className="text-sm text-muted-foreground">No spans found for this field.</p>
            ) : (
              <ul className="flex flex-col gap-1.5">
                {candidates.map(({ span, index }) => {
                  const isPicked = picks[field] === index
                  return (
                    <li key={index}>
                      <button
                        type="button"
                        aria-pressed={isPicked}
                        onClick={() => onPick(field, index)}
                        className={cn(
                          'flex w-full items-center justify-between gap-3 rounded-lg border px-3 py-2 text-left text-sm transition-colors outline-none focus-visible:ring-3 focus-visible:ring-ring/50',
                          isPicked ? 'border-primary bg-primary/5' : 'border-border hover:bg-muted',
                        )}
                      >
                        <span className="min-w-0 break-words">{span.text}</span>
                        <span className="flex shrink-0 items-center gap-2 text-xs tabular-nums text-muted-foreground">
                          {isPicked && <span className="font-medium text-primary">Selected</span>}
                          {formatPercent(span.score)}
                        </span>
                      </button>
                    </li>
                  )
                })}
              </ul>
            )}
          </div>
        )
      })}
    </section>
  )
}
