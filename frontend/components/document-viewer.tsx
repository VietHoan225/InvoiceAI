import { useMemo, useRef, useState, type DragEvent } from 'react'
import { Loader2, Upload } from 'lucide-react'
import { Button } from '@/components/ui/button'
import {
  ACCEPTED_IMAGE_TYPES,
  FIELD_KEYS,
  FIELD_META,
  type BoundingBox,
  type FieldKey,
  type FieldVisibility,
  type Highlight,
  type OcrWord,
} from '@/lib/invoice'
import { cn } from '@/lib/utils'

type DocumentViewerProps = {
  previewUrl: string | null
  words: OcrWord[]
  highlights: Highlight[]
  activeField: FieldKey | null
  showWords: boolean
  visibleFields: FieldVisibility
  isRunning: boolean
  onFileSelect: (file: File) => void
  onShowWordsChange: (show: boolean) => void
  onToggleField: (field: FieldKey) => void
}

function toRect([x0, y0, x1, y1]: BoundingBox) {
  return { x: x0, y: y0, width: x1 - x0, height: y1 - y0 }
}

export function DocumentViewer({
  previewUrl,
  words,
  highlights,
  activeField,
  showWords,
  visibleFields,
  isRunning,
  onFileSelect,
  onShowWordsChange,
  onToggleField,
}: DocumentViewerProps) {
  const inputRef = useRef<HTMLInputElement>(null)
  const [isDragging, setIsDragging] = useState(false)
  const wordByIndex = useMemo(() => new Map(words.map(word => [word.index, word])), [words])

  const visibleHighlights = highlights.filter(
    highlight =>
      visibleFields[highlight.span.field] && (highlight.isPicked || highlight.span.field === activeField),
  )

  function handleDragOver(event: DragEvent<HTMLElement>) {
    event.preventDefault()
    setIsDragging(true)
  }

  function handleDrop(event: DragEvent<HTMLElement>) {
    event.preventDefault()
    setIsDragging(false)
    const file = event.dataTransfer.files[0]
    if (file) onFileSelect(file)
  }

  return (
    <section
      aria-labelledby="document-heading"
      onDragOver={handleDragOver}
      onDragLeave={() => setIsDragging(false)}
      onDrop={handleDrop}
      className="flex min-w-0 flex-col gap-4 rounded-xl border bg-card p-4"
    >
      <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2">
        <h2 id="document-heading" className="text-sm font-semibold">
          Document
        </h2>
        <div className="flex flex-wrap items-center gap-3">
          {previewUrl && (
            <Button variant="outline" size="sm" onClick={() => inputRef.current?.click()} disabled={isRunning}>
              Replace image
            </Button>
          )}
          <label className="flex items-center gap-2 text-xs text-muted-foreground">
            <input
              type="checkbox"
              className="size-4 accent-primary"
              checked={showWords}
              disabled={words.length === 0}
              onChange={event => onShowWordsChange(event.target.checked)}
            />
            Show OCR boxes
          </label>
        </div>
      </div>

      <input
        ref={inputRef}
        type="file"
        accept={ACCEPTED_IMAGE_TYPES.join(',')}
        className="hidden"
        onChange={event => {
          const file = event.target.files?.[0]
          if (file) onFileSelect(file)
          event.target.value = ''
        }}
      />

      <div role="group" aria-label="Show boxes for fields" className="flex flex-wrap gap-2">
        {FIELD_KEYS.map(field => {
          const meta = FIELD_META[field]
          const isVisible = visibleFields[field]
          return (
            <button
              key={field}
              type="button"
              aria-pressed={isVisible}
              onClick={() => onToggleField(field)}
              className={cn(
                'inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-medium transition-colors outline-none focus-visible:ring-3 focus-visible:ring-ring/50',
                isVisible
                  ? 'border-border bg-muted text-foreground'
                  : 'border-dashed border-border text-muted-foreground',
              )}
            >
              <span
                aria-hidden="true"
                className={cn('size-2.5 rounded-full transition-opacity', meta.swatch, !isVisible && 'opacity-30')}
              />
              {meta.label}
            </button>
          )
        })}
      </div>

      {previewUrl ? (
        <div
          className={cn(
            'relative mx-auto w-fit max-w-full overflow-hidden rounded-lg border bg-muted transition-shadow',
            isDragging && 'ring-2 ring-primary',
          )}
        >
          <img
            src={previewUrl}
            alt="Uploaded invoice with extracted fields outlined"
            className={cn(
              'block h-auto max-h-[70vh] w-auto max-w-full transition-opacity duration-200',
              isRunning && 'opacity-75',
            )}
          />
          {isRunning && (
            <div aria-hidden="true" className="pointer-events-none absolute inset-0 overflow-hidden bg-background/15">
              <div className="animate-scan-sweep absolute inset-x-0 h-0.5 bg-sky-500 shadow-[0_0_12px_2px_rgba(14,165,233,0.75)]" />
              <div className="absolute top-3 left-3 inline-flex items-center gap-1.5 rounded-full border bg-background/90 px-2.5 py-1 text-xs font-medium shadow-sm backdrop-blur-xs">
                <Loader2 className="size-3.5 animate-spin text-sky-500" />
                Scanning...
              </div>
            </div>
          )}
          <svg
            viewBox="0 0 1 1"
            preserveAspectRatio="none"
            aria-hidden="true"
            className="pointer-events-none absolute inset-0 size-full"
          >
            {showWords &&
              words.map(word => (
                <rect
                  key={`word-${word.index}`}
                  {...toRect(word.box)}
                  vectorEffect="non-scaling-stroke"
                  strokeWidth={1}
                  className="fill-none stroke-foreground/25"
                />
              ))}
            {visibleHighlights.flatMap(({ span, index, isPicked }) =>
              span.word_indices.flatMap(wordIndex => {
                const word = wordByIndex.get(wordIndex)
                if (!word) return []
                const meta = FIELD_META[span.field]
                return [
                  <rect
                    key={`span-${index}-word-${wordIndex}`}
                    {...toRect(word.box)}
                    vectorEffect="non-scaling-stroke"
                    strokeWidth={isPicked ? 2 : 1.5}
                    strokeDasharray={isPicked ? undefined : '4 3'}
                    className={cn(isPicked ? meta.fill : 'fill-none', meta.stroke)}
                  />,
                ]
              }),
            )}
          </svg>
        </div>
      ) : (
        <div
          className={cn(
            'grid min-h-[28rem] place-items-center rounded-lg border border-dashed p-6 text-center transition-colors',
            isDragging ? 'border-primary bg-primary/5' : 'border-border',
          )}
        >
          <div className="flex flex-col items-center gap-4">
            <span className="grid size-12 place-items-center rounded-full bg-muted">
              <Upload aria-hidden="true" className="size-5 text-muted-foreground" />
            </span>
            <div className="flex flex-col gap-1">
              <p className="text-sm font-medium">Drop an invoice or receipt image here</p>
              <p className="text-xs text-muted-foreground">
                or paste from the clipboard with Ctrl+V or Cmd+V. PNG, JPEG, or WebP up to 10 MB.
              </p>
            </div>
            <Button variant="outline" onClick={() => inputRef.current?.click()} disabled={isRunning}>
              Choose file
            </Button>
          </div>
        </div>
      )}
    </section>
  )
}
