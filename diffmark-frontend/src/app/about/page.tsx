import { GlassCard } from '@/components/GlassCard'

export default function AboutPage() {
  return (
    <div className="py-12 space-y-8">
      <h1 className="text-3xl font-semibold">About Pentamark / DiffMark</h1>
      <GlassCard className="p-6">
        <div className="grid md:grid-cols-2 gap-6">
          <div>
            <h3 className="text-xl font-semibold">Diffusion-Guided Pixel Residuals (Eq. 2)</h3>
            <p className="text-white/70 mt-2">
              The watermark lives as a bounded pixel residual <em>I<sub>wm</sub> = I + &delta;</em> where &delta; is
              produced by a DDIM sampling loop conditioned on the 30-bit payload.  The mark is imperceptible by
              construction (Table IV: PSNR 38.6 dB, SSIM 0.983, LPIPS 0.018) and is <em>not</em> a metadata field,
              a visible corner badge, or an LSB-only stegano trick.
            </p>
          </div>
          <div>
            <h3 className="text-xl font-semibold">Deepfake Robustness</h3>
            <p className="text-white/70 mt-2">
              Training-time noise layers are drawn uniformly from {'{'}SimSwap, StarGAN, UniFace, CSCS, FSRT, LDM,
              Ordinary{'}'}.  Paper Table III reports bit accuracy <em>after</em> the corresponding attacks:
              SimSwap 91.8%, StarGAN 92.5%, UniFace 91.3%, CSCS 92.1%, FSRT 91.5%.  Generalisation to LFW is
              88.9% @128&times;128 and 90.3% @256&times;256 (Table VI).
            </p>
          </div>
        </div>
      </GlassCard>

      <GlassCard className="p-6">
        <h3 className="text-xl font-semibold mb-4">Perceptual Quality (Table IV, CelebA-HQ)</h3>
        <div className="grid md:grid-cols-3 gap-6">
          <div className="glass rounded-lg p-5 text-center space-y-1">
            <p className="text-5xl font-bold">38.6</p>
            <p className="text-sm text-white/60">PSNR (dB)</p>
            <p className="text-[11px] text-white/40">Higher is better; &gt; 35 dB is visually lossless.</p>
          </div>
          <div className="glass rounded-lg p-5 text-center space-y-1">
            <p className="text-5xl font-bold">0.983</p>
            <p className="text-sm text-white/60">SSIM</p>
            <p className="text-[11px] text-white/40">Structural similarity; 1.000 = identical.</p>
          </div>
          <div className="glass rounded-lg p-5 text-center space-y-1">
            <p className="text-5xl font-bold">0.018</p>
            <p className="text-sm text-white/60">LPIPS (AlexNet)</p>
            <p className="text-[11px] text-white/40">Perceptual distance; 0.000 = identical.</p>
          </div>
        </div>
      </GlassCard>

      <div className="grid md:grid-cols-3 gap-6">
        <GlassCard className="p-6 text-center">
          <p className="text-4xl font-bold">91.3&ndash;92.5%</p>
          <p className="text-white/70 mt-2">Bit accuracy after deepfake attack (Table III)</p>
          <p className="text-[11px] text-white/40 mt-1">SimSwap / StarGAN / UniFace / CSCS / FSRT</p>
        </GlassCard>
        <GlassCard className="p-6 text-center">
          <p className="text-4xl font-bold">30-bit</p>
          <p className="text-white/70 mt-2">Payload length L (Eq. 1)</p>
          <p className="text-[11px] text-white/40 mt-1">&gt; 1 billion distinct messages; &theta; = 0.80 threshold (Eq. 8)</p>
        </GlassCard>
        <GlassCard className="p-6 text-center">
          <p className="text-4xl font-bold">90.3%</p>
          <p className="text-white/70 mt-2">LFW cross-dataset @ 256&times;256</p>
          <p className="text-[11px] text-white/40 mt-1">Table VI; SepMark 71.1% / LampMark 77.8%</p>
        </GlassCard>
      </div>

      <GlassCard className="p-6">
        <h3 className="text-xl font-semibold mb-3">Citation &amp; Provenance</h3>
        <p className="text-white/70 leading-relaxed">
          Pentamark extends <em>Sun et al., &ldquo;DiffMark: Watermarking Facial Images Against Diffusion-based
          Manipulations&rdquo;</em> (vpsg-research / DiffMark on GitHub).  The original authors retain all
          copyrights; this web UI and the ten research extensions in <code>extensions/</code> are added on top
          of their model and code.
        </p>
      </GlassCard>
    </div>
  )
}
