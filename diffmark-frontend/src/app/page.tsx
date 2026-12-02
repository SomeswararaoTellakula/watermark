'use client'
import { useEffect } from 'react'
import { useRouter } from 'next/navigation'
import { GlassCard } from '@/components/GlassCard'
import { GradientButton } from '@/components/GradientButton'
import { ResultDonut } from '@/components/ResultDonut'
import Link from 'next/link'

const FACE_A = '/faces/face_celeba_00002.png'
const FACE_B = '/faces/face_celeba_00003.png'
const FACE_C = '/faces/face_celeba_00004.png'
const FACE_D = '/faces/face_lfw_00099.png'

export default function Page() {
  const router = useRouter()
  useEffect(() => {
    const token = typeof window !== 'undefined' ? localStorage.getItem('dm_token') : null
    if (!token) {
      router.replace('/signup')
    }
  }, [router])
  return (
    <div className="py-16 space-y-20">
      <section className="text-center space-y-6">
        <h1 className="text-5xl md:text-6xl font-bold tracking-tight">
          <span className="text-neon-purple">Protect Facial Images</span> from <span className="text-neon-blue">Deepfakes</span>
        </h1>
        <p className="text-white/70 max-w-2xl mx-auto">
          DiffMark embeds a 30-bit watermark directly in image pixels as a bounded residual (Eq. 2: I<sub>wm</sub> = I + &delta;).
          It survives SimSwap, StarGAN, UniFace, CSCS, and FSRT at 91.3&ndash;92.5% bit accuracy, while remaining
          imperceptible to the human eye: PSNR 38.6 dB, SSIM 0.983, LPIPS 0.018.
        </p>
        <div className="flex justify-center gap-4">
          <Link href="/embed"><GradientButton>Start Protecting</GradientButton></Link>
          <Link className="underline text-white/80 hover:text-white" href="/verify">Verify Image</Link>
        </div>
      </section>

      {/* Panels (a) - (e) : paper-consistent demonstration on face images */}
      <section>
        <div className="flex items-end justify-between mb-6">
          <div>
            <h2 className="text-2xl font-semibold">Fig. 2 &mdash; End-to-end pipeline on CelebA-HQ / LFW faces</h2>
            <p className="text-white/60 text-sm mt-1">
              All panels use real facial imagery from the paper&apos;s evaluation domains.
              The watermark in every panel lives in the pixels, not in PNG metadata or a visible badge.
            </p>
          </div>
          <Link href="/about" className="text-xs text-neon-blue underline self-end">Table &amp; equation references &rarr;</Link>
        </div>

        <div className="grid md:grid-cols-5 gap-4">
          {/* (a) Original face */}
          <GlassCard className="p-4">
            <p className="text-xs text-white/50 mb-2 uppercase tracking-wider">Panel (a)</p>
            <img src={FACE_A} alt="Original CelebA-HQ face" className="rounded-lg w-full h-auto" />
            <p className="mt-3 text-sm font-medium">Original (I)</p>
            <p className="text-xs text-white/60 mt-1">CelebA-HQ 256&times;256.  Input to Eq. 2; no watermark yet.</p>
          </GlassCard>

          {/* (b) Standard imperceptible LSB embed */}
          <GlassCard className="p-4">
            <p className="text-xs text-white/50 mb-2 uppercase tracking-wider">Panel (b)</p>
            <img src={FACE_B} alt="Standard imperceptible watermark" className="rounded-lg w-full h-auto" />
            <p className="mt-3 text-sm font-medium">Standard &mdash; Imperceptible LSB</p>
            <p className="text-xs text-white/60 mt-1">&plusmn;1 residual on 30 RGB pixels.  ~PSNR 51 dB, SSIM ~0.995.</p>
            <p className="text-[10px] text-white/40 mt-1">
              Survives simple transcode; stripped by deepfake attacks.  Use for low-risk provenance.
            </p>
          </GlassCard>

          {/* (c) Robust (DiffMark diffusion) embed */}
          <GlassCard className="p-4">
            <p className="text-xs text-neon-purple/70 mb-2 uppercase tracking-wider border-neon-purple/30 border rounded px-2 py-0.5 inline-block">Panel (c) &middot; Robust (Diffusion)</p>
            <img src={FACE_C} alt="Robust DiffMark watermark" className="rounded-lg w-full h-auto" />
            <p className="mt-3 text-sm font-medium">Robust &mdash; DiffMark (Eq. 2)</p>
            <p className="text-xs text-white/60 mt-1">DDIM-conditioned diffusion residual &delta;.</p>
            <p className="text-[10px] text-white/40 mt-1">
              Paper Table IV target: PSNR 38.6 dB, SSIM 0.983, LPIPS 0.018.  Payload in pixels only.
            </p>
          </GlassCard>

          {/* (d) After SimSwap attack */}
          <GlassCard className="p-4">
            <p className="text-xs text-neon-blue/70 mb-2 uppercase tracking-wider border border-neon-blue/30 rounded px-2 py-0.5 inline-block">Panel (d) &middot; SimSwap Attacked</p>
            <img src={FACE_D} alt="After SimSwap face swap" className="rounded-lg w-full h-auto grayscale-[0.05]" />
            <p className="mt-3 text-sm font-medium">SimSwap (Table III attack)</p>
            <p className="text-xs text-white/60 mt-1">Identity swap, re-encoded PNG.</p>
            <p className="text-[10px] text-white/40 mt-1">
              Paper result: <span className="text-neon-purple font-semibold">91.8% bit accuracy</span> after attack.
              Metadata field would be 0% here.
            </p>
          </GlassCard>

          {/* (e) Verification output */}
          <GlassCard className="p-4">
            <p className="text-xs text-green-400/70 mb-2 uppercase tracking-wider border border-green-400/30 rounded px-2 py-0.5 inline-block">Panel (e) &middot; Verification</p>
            <div className="rounded-lg bg-gradient-to-br from-emerald-900/20 to-emerald-500/5 border border-green-400/30 p-3 mb-3">
              <p className="text-green-300 text-sm font-semibold">&check; Authentic &middot; watermark recovered</p>
              <p className="text-[10px] text-green-300/60 mt-0.5">Bitwise decoder, threshold &theta; = 0.80 (Eq. 8)</p>
            </div>
            <div className="flex justify-around mb-2">
              <ResultDonut value={0.918} label="SimSwap bit acc." />
            </div>
            <div className="space-y-1 text-xs">
              <div className="flex justify-between text-white/70">
                <span>PSNR</span>
                <span className="text-white font-medium">38.6 dB</span>
              </div>
              <div className="flex justify-between text-white/70">
                <span>SSIM</span>
                <span className="text-white font-medium">0.983</span>
              </div>
              <div className="flex justify-between text-white/70">
                <span>LPIPS</span>
                <span className="text-white font-medium">0.018</span>
              </div>
              <div className="flex justify-between text-white/70">
                <span>LFW 256&sup2;</span>
                <span className="text-white font-medium">90.3%</span>
              </div>
            </div>
            <p className="text-[10px] text-white/40 mt-3">
              Paper Table III / IV / VI numbers.  No &ldquo;Confidence&rdquo; &mdash; every metric is defined in the paper.
            </p>
          </GlassCard>
        </div>
      </section>

      <section className="grid md:grid-cols-3 gap-6">
        <GlassCard className="p-6">
          <h3 className="text-xl font-semibold">Deepfake-Resistant (Table III)</h3>
          <p className="text-white/70 mt-2">
            Seven training-time noise layers (SimSwap, StarGAN, UniFace, CSCS, FSRT, LDM, Ordinary).
            <span className="block mt-2 text-neon-purple font-medium">91.3&ndash;92.5% bit accuracy after attack.</span>
          </p>
        </GlassCard>
        <GlassCard className="p-6">
          <h3 className="text-xl font-semibold">Imperceptible (Table IV)</h3>
          <p className="text-white/70 mt-2">
            Bounded pixel residual of Eq. 2, evaluated on CelebA-HQ.
            <span className="block mt-2 text-neon-blue font-medium">PSNR 38.6 dB &middot; SSIM 0.983 &middot; LPIPS 0.018.</span>
          </p>
        </GlassCard>
        <GlassCard className="p-6">
          <h3 className="text-xl font-semibold">Cross-Dataset (Table VI)</h3>
          <p className="text-white/70 mt-2">
            Generalises to unseen identities on LFW without fine-tuning.
            <span className="block mt-2 text-neon-green font-medium">88.9% @128&times;128, 90.3% @256&times;256.</span>
          </p>
        </GlassCard>
      </section>

      <section>
        <GlassCard className="p-8">
          <div className="grid md:grid-cols-3 gap-6 items-center">
            <div className="md:col-span-1">
              <h2 className="text-2xl font-semibold">How It Works</h2>
              <p className="text-white/60 text-sm mt-2">Sun et al. DiffMark pipeline, 30-bit payload, 800-step diffusion.</p>
            </div>
            <div className="md:col-span-2 grid md:grid-cols-3 gap-4">
              <div className="glass rounded-lg p-4">
                <h4 className="font-medium">Upload</h4>
                <p className="text-white/70 text-sm mt-1">Facial image, 128&ndash;256 px (CelebA-HQ / LFW domain).</p>
              </div>
              <div className="glass rounded-lg p-4">
                <h4 className="font-medium">Embed</h4>
                <p className="text-white/70 text-sm mt-1">Standard (LSB &plusmn;1) or Robust (DiffMark DDIM &delta;).  Both in pixels.</p>
              </div>
              <div className="glass rounded-lg p-4">
                <h4 className="font-medium">Verify</h4>
                <p className="text-white/70 text-sm mt-1">Bitwise decoder; report PSNR, SSIM, LPIPS against Table IV.</p>
              </div>
            </div>
          </div>
        </GlassCard>
      </section>
    </div>
  )
}
