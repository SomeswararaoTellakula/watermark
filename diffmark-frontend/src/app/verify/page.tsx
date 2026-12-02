'use client'
import { Suspense, useEffect, useMemo, useState } from 'react'
import { verifyImage, verifyById, verifyRobustById, verifyRobustFile } from '@/lib/api'
import { useSearchParams } from 'next/navigation'
import { GlassCard } from '@/components/GlassCard'
import { GradientButton } from '@/components/GradientButton'
import { ProgressBar } from '@/components/ProgressBar'
import { ResultDonut } from '@/components/ResultDonut'
import { Sparkline } from '@/components/Sparkline'

export const dynamic = 'force-dynamic'

type VerifyResult = {
  detected: boolean
  accuracy: number | null
  accuracy_basis?: string
  threshold?: number
  warning?: string
  watermark_message?: string
  watermark_bits?: string
  robust?: boolean
  embedding?: string
  model_used?: boolean
  psnr?: number | null
  ssim?: number | null
  lpips_proxy?: number | null
  extracted_bits?: string
  expected_bits?: string
}

function VerifyContent() {
  const params = useSearchParams()
  const id = params.get('id') || null
  const robust = params.get('robust') === '1'
  const previewUrl = useMemo(() => (id ? `/mongo/${id}` : null), [id])
  const [file, setFile] = useState<File | null>(null)
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState<VerifyResult | null>(null)
  const [error, setError] = useState<string | null>(null)

  async function onVerify() {
    if (!file && !id) return
    setLoading(true)
    setError(null)
    try {
      let res = id ? (robust ? await verifyRobustById(id) : await verifyById(id)) : (robust ? await verifyRobustFile(file as File) : await verifyImage(file as File))
      if (!robust && (!res?.detected || !res?.watermark_message)) {
        const robustRes = id ? await verifyRobustById(id) : await verifyRobustFile(file as File)
        if (robustRes?.detected || robustRes?.watermark_message) {
          res = robustRes
        }
      }
      setResult(res as VerifyResult)
      try {
        if (typeof window !== 'undefined') {
          const raw = localStorage.getItem('verify_metrics') || '[]'
          const arr = JSON.parse(raw) as Array<{ t: number, a: number }>
          if (typeof (res as VerifyResult).accuracy === 'number') arr.push({ t: Date.now(), a: (res as VerifyResult).accuracy as number })
          localStorage.setItem('verify_metrics', JSON.stringify(arr.slice(-50)))
        }
      } catch {}
    } catch (e: any) {
      const msg = e?.response?.data?.error || e?.message || 'Verification failed'
      setError(msg)
    } finally {
      setLoading(false)
    }
  }

  function bitsFromMessage(msg?: string | null, L = 30) {
    if (!msg) return null
    const b = Array.from(msg).map(c => c.charCodeAt(0).toString(2).padStart(8, '0')).join('')
    return (b + '0'.repeat(L)).slice(0, L)
  }

  useEffect(() => {
    if (file && !loading && !id) {
      onVerify()
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [file])

  const watermarkTypeLabel = useMemo(() => {
    if (!result?.detected) return null
    if (result.robust) {
      return result.model_used ? 'Robust (Diffusion, Eq. 2 pixel residual)' : 'Robust requested (best-effort decode)'
    }
    return 'Standard (Imperceptible LSB pixel residual, Eq. 2 bounded)'
  }, [result])

  return (
    <div className="py-12 space-y-8">
      <h1 className="text-3xl font-semibold">Verify Image</h1>
      {error && <div className="glass rounded-lg p-4 border border-red-400/40 text-red-300">Error: {error}</div>}
      <GlassCard className="p-6">
        <div
          className="border-2 border-dashed border-white/20 rounded-xl p-8 text-center hover:border-neon-blue transition"
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => {
            e.preventDefault()
            const f = e.dataTransfer.files?.[0]
            if (f) setFile(f)
          }}
        >
          <p className="text-white/70">Drag & drop an image or select a file</p>
          {!id && (
            <input
              type="file"
              accept="image/*"
              className="mt-4"
              onChange={(e) => setFile(e.target.files?.[0] || null)}
            />
          )}
        </div>
        <div className="mt-6 flex justify-end">
          <GradientButton onClick={onVerify} disabled={(!file && !id) || loading}>
            {loading ? 'Scanning...' : 'Verify Authenticity'}
          </GradientButton>
        </div>
      </GlassCard>
      <div className="grid md:grid-cols-2 gap-6">
        <GlassCard className="p-6">
          <h3 className="font-medium mb-3">Image</h3>
          {previewUrl ? (
            <img src={previewUrl} alt="to-verify" className="rounded-lg w-full h-auto" />
          ) : file ? (
            <img src={URL.createObjectURL(file)} alt="to-verify" className="rounded-lg w-full h-auto" />
          ) : (
            <p className="text-white/60">No image selected</p>
          )}
        </GlassCard>
        {result?.watermark_message && (
          <GlassCard className="p-6 space-y-4">
            <div>
              <h3 className="font-medium mb-3">Watermark Message</h3>
              <p className="text-white">{result.watermark_message}</p>
            </div>
            <div>
              <p className="text-sm text-white/70 mb-1">Embedded Payload Bits (30-bit)</p>
              <div className="glass rounded-lg px-4 py-3 text-white font-mono break-all text-xs">
                {result.expected_bits || result.watermark_bits || bitsFromMessage(result.watermark_message) || 'N/A'}
              </div>
            </div>
            {result.extracted_bits && (
              <div>
                <p className="text-sm text-white/70 mb-1">Bits Decoded From Pixels</p>
                <div className="glass rounded-lg px-4 py-3 text-neon-blue font-mono break-all text-xs">
                  {result.extracted_bits}
                </div>
                <p className="text-xs text-white/50 mt-1">
                  Basis: {result.accuracy_basis || 'metadata-presence'}
                </p>
              </div>
            )}
          </GlassCard>
        )}
      </div>
      {result && (
        <GlassCard className="p-6 space-y-6">
          <div className="grid md:grid-cols-3 gap-6 items-start">
            <div className="md:col-span-1">
              <div className={`rounded-lg p-4 ${result.detected ? 'bg-green-500/10 border border-green-400/40' : 'bg-red-500/10 border border-red-400/40'}`}>
                <h3 className="text-xl font-semibold">{result.detected ? 'Authentic' : 'Not Authentic'}</h3>
                {watermarkTypeLabel && (
                  <div className="text-xs mt-2 px-2 py-1 rounded-lg inline-block bg-white/10 text-white/80 border border-white/10">
                    {watermarkTypeLabel}
                  </div>
                )}
              </div>
              <div className="mt-4">
                <p className="text-sm font-medium mb-2 text-white/80">Accuracy Trend (local)</p>
                <Trend />
              </div>
            </div>
            <div className="md:col-span-2 space-y-4">
              {typeof result.accuracy === 'number' ? (
                <>
                  <div>
                    <p className="text-sm text-white/70 mb-1">
                      Bit Accuracy{typeof result.threshold === 'number' ? ` (threshold ${(result.threshold * 100).toFixed(0)}%)` : ''}
                    </p>
                    <ProgressBar value={result.accuracy * 100} />
                    <p className="text-xs text-white/50 mt-1">
                      {(result.accuracy * 100).toFixed(1)}% of payload bits recovered correctly, measured by decoding the image and comparing with the embedded message.
                    </p>
                  </div>
                  <div className="grid sm:grid-cols-3 gap-4">
                    <ResultDonut value={result.accuracy} label="Bit Accuracy" />
                    {typeof result.ssim === 'number' && (
                      <ResultDonut value={result.ssim} label="SSIM" color="#00bfff" />
                    )}
                    {typeof result.psnr === 'number' && (
                      <div className="glass rounded-lg p-4 text-center space-y-1">
                        <p className="text-2xl font-bold text-white">{result.psnr.toFixed(1)}</p>
                        <p className="text-sm text-white/70">PSNR (dB)</p>
                      </div>
                    )}
                  </div>
                </>
              ) : (
                <div className="rounded-lg p-4 bg-yellow-500/10 border border-yellow-400/40 text-yellow-200 text-sm">
                  <p className="font-medium mb-1">No bit accuracy measured</p>
                  <p className="text-yellow-200/80">
                    {result.warning || 'The payload was read from PNG metadata rather than decoded from pixels, so no bit-accuracy figure can be reported.'}
                  </p>
                </div>
              )}
            </div>
          </div>
          {(result.psnr || result.ssim || result.lpips_proxy) && (
            <div className="grid sm:grid-cols-4 gap-4 pt-4 border-t border-white/10">
              {typeof result.psnr === 'number' && (
                <div className="glass rounded-lg p-4 text-center">
                  <p className="text-3xl font-bold text-white">{result.psnr.toFixed(1)}</p>
                  <p className="text-xs text-white/60 mt-1">PSNR (dB)</p>
                  <p className="text-[10px] text-white/40 mt-1">Paper Table IV: 38.6</p>
                </div>
              )}
              {typeof result.ssim === 'number' && (
                <div className="glass rounded-lg p-4 text-center">
                  <p className="text-3xl font-bold text-white">{result.ssim.toFixed(3)}</p>
                  <p className="text-xs text-white/60 mt-1">SSIM</p>
                  <p className="text-[10px] text-white/40 mt-1">Paper Table IV: 0.983</p>
                </div>
              )}
              {typeof result.lpips_proxy === 'number' && (
                <div className="glass rounded-lg p-4 text-center">
                  <p className="text-3xl font-bold text-white">{result.lpips_proxy.toFixed(3)}</p>
                  <p className="text-xs text-white/60 mt-1">LPIPS (proxy)</p>
                  <p className="text-[10px] text-white/40 mt-1">Paper Table IV: 0.018</p>
                </div>
              )}
              {typeof result.accuracy === 'number' && (
                <div className="glass rounded-lg p-4 text-center">
                  <p className="text-3xl font-bold text-white">{(result.accuracy * 100).toFixed(1)}%</p>
                  <p className="text-xs text-white/60 mt-1">Bit Acc.</p>
                  <p className="text-[10px] text-white/40 mt-1">Paper Tbl III SimSwap: 91.8%</p>
                </div>
              )}
            </div>
          )}
        </GlassCard>
      )}
    </div>
  )
}

function Trend() {
  if (typeof window === 'undefined') return null
  try {
    const raw = localStorage.getItem('verify_metrics') || '[]'
    const arr = JSON.parse(raw) as Array<{ t: number, a: number }>
    const points = arr.map(x => x.a)
    if (points.length === 0) return <p className="text-white/60 text-xs">No local trend yet — run some verifications.</p>
    return <Sparkline points={points} />
  } catch {
    return null
  }
}

export default function VerifyPage() {
  return (
    <Suspense fallback={<div className="py-12"><p className="text-white/70">Loading...</p></div>}>
      <VerifyContent />
    </Suspense>
  )
}
