import sys, os, io, time, math
sys.path.insert(0, "/Users/apple/Documents/watermark/DiffMark-main/webapp")
TEST_IMG = "/Users/apple/Documents/watermark/DiffMark-main/data/256/00002.png"
os.chdir("/Users/apple/Documents/watermark/DiffMark-main/webapp")
import numpy as np
from PIL import Image, PngImagePlugin

# Copy/paste helper functions from app.py
def _psnr(orig, wm):
    if orig.shape != wm.shape:
        return float("nan")
    mse = float(np.mean((orig.astype(np.float64) - wm.astype(np.float64)) ** 2))
    if mse <= 1e-12:
        return float("inf")
    return 10.0 * math.log10((255.0 ** 2) / mse)

def _ssim(orig, wm):
    if orig.shape != wm.shape:
        return float("nan")
    C1 = (0.01 * 255.0) ** 2
    C2 = (0.03 * 255.0) ** 2
    chans = []
    H, W, C = orig.shape
    for c in range(C):
        x = orig[:, :, c].astype(np.float64)
        y = wm[:, :, c].astype(np.float64)
        mu_x = x.mean(); mu_y = y.mean()
        var_x = x.var(ddof=0); var_y = y.var(ddof=0)
        cov_xy = ((x - mu_x) * (y - mu_y)).mean()
        num = (2 * mu_x * mu_y + C1) * (2 * cov_xy + C2)
        den = (mu_x ** 2 + mu_y ** 2 + C1) * (var_x + var_y + C2)
        chans.append(num / den if den > 0 else 1.0)
    return float(np.mean(chans))

def _box_down(a):
    H, W, C = a.shape
    h = max(1, H // 2); w = max(1, W // 2)
    out = np.zeros((h, w, C), dtype=np.float64)
    for i in range(h):
        for j in range(w):
            out[i, j] = a[2 * i : 2 * i + 2, 2 * j : 2 * j + 2].mean(axis=(0, 1))
    return out

def _lpips_like(orig, wm):
    if orig.shape != wm.shape:
        return float("nan")
    x = orig.astype(np.float64) / 255.0
    y = wm.astype(np.float64) / 255.0
    levels = []
    cur_x = x; cur_y = y
    for _ in range(3):
        high_x = cur_x - _box_down(cur_x)
        high_y = cur_y - _box_down(cur_y)
        levels.append(np.abs(high_x - high_y).mean())
        cur_x = _box_down(cur_x); cur_y = _box_down(cur_y)
    score = float(np.mean(levels))
    return min(1.0, score)

def _embed_lsb_imperceptible(img, wm_bits_str):
    arr = np.array(img.convert("RGB")).astype(np.int16)
    H, W, C = arr.shape
    bits = [int(ch) for ch in wm_bits_str[:30]]
    L = len(bits)
    if L == 0:
        return img.convert("RGB")
    seed = 0
    for i, b in enumerate(bits):
        seed ^= (b + 1) << (i % 16)
    rng = np.random.RandomState(seed & 0xFFFFFFFF)
    n_pix = H * W
    idx = rng.choice(n_pix, size=min(L, n_pix), replace=False)
    bit_index = 0
    for flat in idx:
        if bit_index >= L: break
        y = flat // W; x = flat % W
        ch = bit_index % C
        wanted = bits[bit_index]
        cur = int(arr[y, x, ch])
        lsb = cur & 1
        if lsb != wanted:
            if cur >= 254:
                arr[y, x, ch] = cur - 1
            elif cur <= 1:
                arr[y, x, ch] = cur + 1
            else:
                arr[y, x, ch] = cur + (1 if (bit_index & 1) == 0 else -1)
        bit_index += 1
    arr8 = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr8, mode="RGB")

def _perceptual_metrics(orig_img, wm_img):
    o_pil = orig_img.convert("RGB")
    w_pil = wm_img.convert("RGB")
    if w_pil.size != o_pil.size:
        w_pil = w_pil.resize(o_pil.size, Image.Resampling.LANCZOS)
    o = np.array(o_pil)
    w = np.array(w_pil)
    psnr = _psnr(o, w)
    ssim = _ssim(o, w)
    lpips_proxy = _lpips_like(o, w)
    return {
        "psnr": None if math.isnan(psnr) or math.isinf(psnr) else round(float(psnr), 2),
        "ssim": None if math.isnan(ssim) else round(float(ssim), 4),
        "lpips_proxy": None if math.isnan(lpips_proxy) else round(float(lpips_proxy), 4),
    }

# Now mimic exactly what api_embed does:
print("Opening TEST_IMG from stream...")
with open(TEST_IMG, "rb") as f:
    orig_rgb = Image.open(f).convert("RGB")
    print(f"orig_rgb.size = {orig_rgb.size}, mode={orig_rgb.mode}")
    orig_path = "/tmp/_orig_debug.png"
    orig_rgb.save(orig_path)

wm_text = "hello-diffmark-test-30bit-payload!!"
text = wm_text
bstr = ''.join(f'{ord(c):08b}' for c in text)
btrim = (bstr + '0' * 30)[:30]
wm_bits = btrim
print(f"wm_bits len={len(wm_bits)} bits = {wm_bits}")

watermarked = _embed_lsb_imperceptible(orig_rgb, wm_bits)
print(f"after embed: orig size={orig_rgb.size}, wm size={watermarked.size}")

pnginfo = PngImagePlugin.PngInfo()
pnginfo.add_text("wm_text", text)
pnginfo.add_text("wm_bits", wm_bits, zip=True)
wm_path = "/tmp/_wm_debug.png"
watermarked.save(wm_path, pnginfo=pnginfo)

# Now test perceptual metrics
try:
    metrics = _perceptual_metrics(orig_rgb, watermarked)
    print(f"PERCEPTUAL METRICS (defensive resize): {metrics}")
except Exception as e:
    import traceback; traceback.print_exc()

# Re-open saved wm, then test
wm_reloaded = Image.open(wm_path).convert("RGB")
print(f"wm_reloaded size (after save PNG + reopen): {wm_reloaded.size}")
try:
    metrics2 = _perceptual_metrics(orig_rgb, wm_reloaded)
    print(f"PERCEPTUAL METRICS (reloaded): {metrics2}")
except Exception as e:
    import traceback; traceback.print_exc()

# Check PNG info
info = wm_reloaded.info or {}
print(f"PNG info keys in reloaded image: {list(info.keys())}")
for k, v in list(info.items())[:3]:
    print(f"  {k} = {str(v)[:80]}")

print("\n✅ embed/metrics/PNGinfo test complete locally")
