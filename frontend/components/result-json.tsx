import { useState } from 'react'
import { Button } from '@/components/ui/button'

type ResultJsonProps = {
  payload: object | null
}

export function ResultJson({ payload }: ResultJsonProps) {
  const [copied, setCopied] = useState(false)
  const json = payload === null ? null : JSON.stringify(payload, null, 2)

  async function copyJson() {
    if (!json) return
    try {
      await navigator.clipboard.writeText(json)
      setCopied(true)
      window.setTimeout(() => setCopied(false), 1500)
    } catch {
      setCopied(false)
    }
  }

  return (
    <section aria-labelledby="json-heading" className="flex min-w-0 flex-col gap-3">
      <div className="flex items-center justify-between gap-2">
        <h2 id="json-heading" className="text-sm font-semibold">
          JSON output
        </h2>
        <Button variant="outline" size="sm" onClick={copyJson} disabled={!json}>
          {copied ? 'Copied' : 'Copy JSON'}
        </Button>
      </div>
      {json ? (
        <pre className="max-h-96 overflow-auto rounded-lg border bg-muted/40 p-3 text-xs leading-relaxed">
          <code>{json}</code>
        </pre>
      ) : (
        <p className="text-sm text-muted-foreground">The structured output appears after extraction.</p>
      )}
    </section>
  )
}
