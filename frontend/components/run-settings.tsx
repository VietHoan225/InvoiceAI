import { Loader2 } from 'lucide-react'
import { Button } from '@/components/ui/button'
import {
  DEVICES,
  DEVICE_LABELS,
  OCR_ENGINES,
  OCR_ENGINE_LABELS,
  SAMPLE_INVOICES,
  type Device,
  type OcrEngine,
  type RunStatus,
  type SampleInvoice,
} from '@/lib/invoice'

const selectClassName =
  'h-8 w-full rounded-lg border border-input bg-background px-2.5 text-sm outline-none focus-visible:ring-3 focus-visible:ring-ring/50 disabled:opacity-50'

type RunSettingsProps = {
  hasSource: boolean
  hasResult: boolean
  ocrEngine: OcrEngine
  device: Device
  status: RunStatus
  error: string | null
  onSampleSelect: (sample: SampleInvoice) => void
  onOcrEngineChange: (engine: OcrEngine) => void
  onDeviceChange: (device: Device) => void
  onRun: () => void
  onClear: () => void
}

export function RunSettings({
  hasSource,
  hasResult,
  ocrEngine,
  device,
  status,
  error,
  onSampleSelect,
  onOcrEngineChange,
  onDeviceChange,
  onRun,
  onClear,
}: RunSettingsProps) {
  const isRunning = status === 'running'

  return (
    <section aria-labelledby="settings-heading" className="flex flex-col gap-4 rounded-xl border bg-card p-4">
      <h2 id="settings-heading" className="text-sm font-semibold">
        Run settings
      </h2>

      <div className="flex flex-wrap items-end gap-x-6 gap-y-4">
        <fieldset className="flex flex-col gap-2">
          <legend className="mb-2 text-sm font-medium">Sample invoices</legend>
          <div className="flex flex-wrap gap-2">
            {SAMPLE_INVOICES.map(sample => (
              <Button
                key={sample.fileName}
                variant="outline"
                size="sm"
                onClick={() => onSampleSelect(sample)}
                disabled={isRunning}
              >
                {sample.label}
              </Button>
            ))}
          </div>
        </fieldset>

        <label className="flex w-44 flex-col gap-1.5 text-sm font-medium">
          OCR engine
          <select
            value={ocrEngine}
            disabled={isRunning}
            onChange={event => onOcrEngineChange(event.target.value as OcrEngine)}
            className={selectClassName}
          >
            {OCR_ENGINES.map(engine => (
              <option key={engine} value={engine}>
                {OCR_ENGINE_LABELS[engine]}
              </option>
            ))}
          </select>
        </label>

        <label className="flex w-36 flex-col gap-1.5 text-sm font-medium">
          Device
          <select
            value={device}
            disabled={isRunning}
            onChange={event => onDeviceChange(event.target.value as Device)}
            className={selectClassName}
          >
            {DEVICES.map(option => (
              <option key={option} value={option}>
                {DEVICE_LABELS[option]}
              </option>
            ))}
          </select>
        </label>

        <div className="ml-auto flex gap-2">
          <Button onClick={onRun} disabled={!hasSource || isRunning}>
            {isRunning && <Loader2 aria-hidden="true" className="mr-1.5 size-3.5 animate-spin" />}
            {isRunning ? 'Scanning...' : 'Run extraction'}
          </Button>
          <Button variant="outline" onClick={onClear} disabled={!hasSource && !hasResult}>
            Clear
          </Button>
        </div>
      </div>

      {error && (
        <p role="alert" className="text-sm text-destructive">
          {error}
        </p>
      )}
    </section>
  )
}
