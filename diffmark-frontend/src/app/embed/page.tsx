'use client'
import { useMemo, useRef, useState } from 'react'
import { embedWatermark, embedWatermarkRobust, robustStatus, robustReload } from '@/lib/api'
import Link from 'next/link'
import { GlassCard } from '@/components/GlassCard'
import { GradientButton } from '@/components/GradientButton'
import { ResultDonut } from '@/components/ResultDonut'

type EmbedResult = {
  watermarked_image_url: string
  id?: string
  robust?: boolean
  model_used?: boolean
  embedding?: string
  psnr?: number | null
  ssim?: number | null
  lpips_proxy?: number | null
  metrics_basis?: string
}

export default function EmbedPage() {
  const [file, setFile] = useState<File | null>(null)
  const [wm, setWm] = useState('')
  const [loading, setLoading] = useState(false)
  const [resultUrl, setResultUrl] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [id, setId] = useState<string | null>(null)
  const [robust, setRobust] = useState(false)
  const inputRef = useRef<HTMLInputElement | null>(null)
  const [result, setResult] = useState<EmbedResult | null>(null)
  const [noticeLevel, setNoticeLevel] = useState<'ok' | 'warn' | 'err'>('ok')
  const [notice, setNotice] = useState<string | null>(null)

  async function onEmbed() {
    if (!file) return
    setLoading(true)
    setError(null)
    setNotice(null)
    setResult(null)
    try {
      if (robust) {
        try {
          await robustReload()
        } catch {}
      }
      const res = robust ? await embedWatermarkRobust(file, wm) : await embedWatermark(file, wm)
      const r = res as EmbedResult
      setResultUrl(r.watermarked_image_url)
      if (r.id) setId(r.id)
      setResult(r)
      if (r.robust && r.model_used) {
        setNoticeLevel('ok')
        setNotice('Robust DiffMark watermark embedded via Eq. 2 bounded pixel residual (guided diffusion DDIM). Payload lives in image pixels, not PNG metadata.')
      } else if (r.robust) {
        setNoticeLevel('err')
        setNotice('Robust (Diffusion) embedding could not be performed — see error above. Use Standard mode until a trained checkpoint is available.')
      } else {
        setNoticeLevel('ok')
        setNotice('Standard imperceptible watermark embedded via Eq. 2 bounded pixel residual (LSB ±1 spread over 30 RGB pixels). Survives simple transcode; use Robust (Diffusion) for deepfake resistance.')
      }
    } catch (e: any) {
      const data = e?.response?.data
      const detail = typeof data === 'object' && data && 'error' in data ? (data as any).error : null
      const msg = detail || e?.message || 'Failed to embed watermark'
      setError(msg)
      setNoticeLevel('err')
      setNotice(null)
    } finally {
      setLoading(false)
    }
  }

  const noticeBorder = useMemo(() => {
    switch (noticeLevel) {
      case 'ok':
        return 'border-green-400/40 text-green-300'
      case 'warn':
        return 'border-yellow-400/40 text-yellow-200'
      case 'err':
        return 'border-red-400/40 text-red-300'
    }
  }, [noticeLevel])

  return (
    <div className="py-12 space-y-8">
      <h1 className="text-3xl font-semibold">Embed Watermark</h1>
      {error && <div className="glass rounded-lg p-4 border border-red-400/40 text-red-300 space-y-2">
        <p className="font-medium">Robust mode not available</p>
        <p className="text-red-300/80 text-sm">{error}</p>
        <p className="text-red-300/70 text-xs">You can either untick &ldquo;Robust (Diffusion)&rdquo; to use Standard imperceptible mode, or install the missing dependency/checkpoint.</p>
      </div>}
      {notice && <div className={`glass rounded-lg p-4 border ${noticeBorder}`}>{notice}</div>}
      <GlassCard className="p-6">
        <div
          className="border-2 border-dashed border-white/20 rounded-xl p-8 text-center hover:border-neon-purple transition"
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => {
            e.preventDefault()
            const f = e.dataTransfer.files?.[0]
            if (f) setFile(f)
          }}
        >
          <p className="text-white/70">Drag & drop a face image (CelebA-HQ / LFW domain recommended) or select a file</p>
          <input
            id="fileInput"
            type="file"
            accept="image/*"
            className="mt-4 glass rounded-lg px-4 py-3 block w-full"
            ref={inputRef}
            onChange={(e) => setFile(e.target.files?.[0] || null)}
          />
          <div className="mt-3 text-white/60 text-sm">Or drag-and-drop an image above</div>
        </div>
        <div className="mt-6 flex items-center gap-4">
          <input
            className="glass rounded-lg px-4 py-3 flex-1"
            placeholder="Secret watermark text (30-bit payload)"
            value={wm}
            onChange={(e) => setWm(e.target.value)}
          />
          <label className="flex items-center gap-2 text-white/80">
            <input type="checkbox" checked={robust} onChange={(e) => setRobust(e.target.checked)} />
            Robust (DiffMark — deepfake resistant, Table III: 91.3&ndash;92.5%)
          </label>
          <GradientButton onClick={onEmbed} disabled={!file || loading}>
            {loading ? 'Embedding...' : 'Embed Watermark'}
          </GradientButton>
        </div>
      </GlassCard>
      <div className="grid md:grid-cols-2 gap-6">
        <GlassCard className="p-6">
          <h3 className="font-medium mb-3">Original</h3>
          {file ? (
            <img src={URL.createObjectURL(file)} alt="original" className="rounded-lg w-full h-auto" />
          ) : (
            <div className="space-y-2">
              <p className="text-white/60">No image selected.</p>
              <p className="text-xs text-white/40">The paper evaluates on <em>CelebA-HQ</em> and <em>LFW</em> facial imagery. For best consistency with Table III/IV numbers, upload a face photograph (frontal, roughly 128&times;128 or 256&times;256).</p>
            </div>
          )}
        </GlassCard>
        <GlassCard className="p-6">
          <h3 className="font-medium mb-3">Watermarked (both modes are imperceptible)</h3>
          {resultUrl ? (
            <img src={resultUrl} alt="watermarked" className="rounded-lg w-full h-auto" />
          ) : (
            <div className="space-y-2">
              <p className="text-white/60">No result yet.</p>
              <p className="text-xs text-white/40">Neither Standard nor Robust mode produces a visible badge. Per Table IV the target is PSNR 38.6 dB, SSIM 0.983, LPIPS 0.018.</p>
            </div>
          )}
        </GlassCard>
      </div>
      {result && (result.psnr || result.ssim || result.lpips_proxy) && (
        <GlassCard className="p-6">
          <h3 className="font-medium mb-4">Perceptual Quality (vs original)</h3>
          <div className="grid sm:grid-cols-4 gap-4">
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
            {typeof result.ssim === 'number' && (
              <div className="glass rounded-lg p-4 flex items-center justify-center">
                <ResultDonut value={result.ssim} label="SSIM" color="#00bfff" />
              </div>
            )}
          </div>
          {result.metrics_basis && (
            <p className="text-[10px] text-white/40 mt-4">{result.metrics_basis}</p>
          )}
        </GlassCard>
      )}
      {resultUrl && (
        <div className="flex items-center justify-end gap-6">
          <a href={resultUrl} download className="underline">Download PNG</a>
          {id && (
            <Link href={`/verify?id=${id}${robust ? '&robust=1' : ''}`} prefetch={false} className="underline">
              Verify This Image
            </Link>
          )}
        </div>
      )}
    </div>
  )
}
