import { Button } from '@/components/ui/button'
import { FIELD_META, formatPercent, getConfidenceLevel, type FieldKey } from '@/lib/invoice'
import { cn } from '@/lib/utils'

type FieldCardProps = {
  field: FieldKey
  value: string | null
  modelValue: string | null
  confidence: number | null
  candidateCount: number
  isActive: boolean
  onActivate: () => void
  onDeactivate: () => void
  onEdit: (text: string) => void
  onReset: () => void
}

const CONFIDENCE_TONE = {
  high: 'bg-emerald-500/15 text-emerald-700 dark:text-emerald-300',
  medium: 'bg-amber-500/15 text-amber-700 dark:text-amber-300',
  low: 'bg-red-500/15 text-red-700 dark:text-red-300',
} as const

const CONFIDENCE_LABEL = {
  high: 'High',
  medium: 'Check',
  low: 'Review',
} as const

function ConfidenceBadge({ score }: { score: number | null }) {
  if (score === null) {
    return <span className="rounded-full bg-muted px-2 py-0.5 text-xs text-muted-foreground">Not detected</span>
  }
  const level = getConfidenceLevel(score)
  return (
    <span className={cn('rounded-full px-2 py-0.5 text-xs font-medium tabular-nums', CONFIDENCE_TONE[level])}>
      {formatPercent(score)} · {CONFIDENCE_LABEL[level]}
    </span>
  )
}

export function FieldCard({
  field,
  value,
  modelValue,
  confidence,
  candidateCount,
  isActive,
  onActivate,
  onDeactivate,
  onEdit,
  onReset,
}: FieldCardProps) {
  const meta = FIELD_META[field]
  const headingId = `field-${field}-heading`
  const isEdited = value !== modelValue

  return (
    <article
      aria-labelledby={headingId}
      onMouseEnter={onActivate}
      onMouseLeave={onDeactivate}
      onFocus={onActivate}
      onBlur={onDeactivate}
      className={cn(
        'flex min-w-0 flex-col gap-3 rounded-xl border bg-card p-4 transition-shadow',
        isActive && 'ring-2 ring-ring/50',
      )}
    >
      <div className="flex items-center justify-between gap-2">
        <h3 id={headingId} className="flex items-center gap-2 text-sm font-medium">
          <span aria-hidden="true" className={cn('size-2.5 rounded-full', meta.swatch)} />
          {meta.label}
        </h3>
        {isEdited ? (
          <span className="rounded-full bg-primary/10 px-2 py-0.5 text-xs font-medium text-primary">Edited</span>
        ) : (
          <ConfidenceBadge score={confidence} />
        )}
      </div>

      <input
        aria-label={`${meta.label} value`}
        value={value ?? ''}
        placeholder="Not detected"
        spellCheck={false}
        onChange={event => onEdit(event.target.value)}
        className="h-9 w-full rounded-lg border border-input bg-background px-3 text-sm outline-none focus-visible:ring-3 focus-visible:ring-ring/50"
      />

      {candidateCount > 1 && (
        <p className="text-xs text-muted-foreground">
          {candidateCount} candidate spans. Choose one in the Candidates tab.
        </p>
      )}

      {isEdited && (
        <div>
          <Button variant="ghost" size="sm" onClick={onReset}>
            Reset to model value
          </Button>
        </div>
      )}
    </article>
  )
}
