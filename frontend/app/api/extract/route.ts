import { NextResponse } from 'next/server'
import { buildDemoResult } from '@/lib/demo-result'
import {
  ACCEPTED_IMAGE_TYPES,
  DEVICES,
  MAX_IMAGE_BYTES,
  OCR_ENGINES,
  type Device,
  type OcrEngine,
} from '@/lib/invoice'

export const runtime = 'nodejs'

const DEFAULT_BACKEND_URL = 'http://127.0.0.1:8000'

function getBackendUrl(): string {
  return (process.env.INVOICEAI_BACKEND_URL ?? DEFAULT_BACKEND_URL).replace(/\/+$/, '')
}

function readOption<T extends string>(value: FormDataEntryValue | null, allowed: readonly T[], fallback: T): T {
  return allowed.find(option => option === value) ?? fallback
}

export async function POST(request: Request) {
  const form = await request.formData().catch(() => null)
  if (!form) {
    return NextResponse.json({ error: 'Send the invoice as multipart form data.' }, { status: 400 })
  }

  const image = form.get('image')
  if (!(image instanceof File)) {
    return NextResponse.json({ error: 'Attach an invoice image.' }, { status: 400 })
  }
  if (!ACCEPTED_IMAGE_TYPES.includes(image.type)) {
    return NextResponse.json({ error: 'Use a PNG, JPEG, or WebP image.' }, { status: 415 })
  }
  if (image.size > MAX_IMAGE_BYTES) {
    return NextResponse.json({ error: 'Images must be 10 MB or smaller.' }, { status: 413 })
  }

  const ocrEngine: OcrEngine = readOption(form.get('ocr_engine'), OCR_ENGINES, 'paddle')
  const device: Device = readOption(form.get('device'), DEVICES, 'cpu')

  const imageBuffer = Buffer.from(await image.arrayBuffer())
  const imageBase64 = imageBuffer.toString('base64')

  try {
    const backendResponse = await fetch(`${getBackendUrl()}/extract`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        image_base64: imageBase64,
        ocr_engine: ocrEngine,
        device,
      }),
      signal: AbortSignal.timeout(60_000),
    })

    const payload = (await backendResponse.json().catch(() => null)) as Record<string, unknown> | null

    if (backendResponse.ok && payload) {
      return NextResponse.json(payload)
    }

    // 503 means backend is up but model artifacts/runtime are unavailable -> fall back to demo
    if (backendResponse.status !== 503 && payload) {
      return NextResponse.json(
        { error: typeof payload.error === 'string' ? payload.error : 'Extraction backend error.' },
        { status: backendResponse.status },
      )
    }
  } catch {
    // Backend unreachable or timed out -> fall back to demo mode
  }

  await new Promise(resolve => setTimeout(resolve, 400))
  return NextResponse.json(buildDemoResult({ ocrEngine, device }))
}
