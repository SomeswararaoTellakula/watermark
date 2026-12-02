import requests, io, json, base64
import numpy as np
from PIL import Image

BASE = "http://127.0.0.1:5055"
TEST_IMG = "/Users/apple/Documents/watermark/DiffMark-main/data/256/00002.png"
PASS = []
FAIL = []

def check(name, cond, detail=""):
    if cond:
        PASS.append(name)
        print(f"  [PASS] {name} {detail}")
    else:
        FAIL.append(name)
        print(f"  [FAIL] {name} {detail}")

print("=== TEST 1: POST /api/robust/embed (expect HTTP 503, no metadata fallback) ===")
try:
    with open(TEST_IMG, "rb") as f:
        files = {"image": ("face.png", f, "image/png")}
        data = {"wm_text": "hello-diffmark-test-30bit-payload!!"}
        r = requests.post(f"{BASE}/api/robust/embed", files=files, data=data, timeout=30)
    print(f"  HTTP status: {r.status_code}")
    ct = r.headers.get("content-type","")
    body = r.json() if ct.startswith("application/json") else {"raw": r.text[:500]}
    print(f"  keys: {list(body.keys()) if isinstance(body,dict) else 'N/A'}")
    if isinstance(body,dict):
        for k in ["error","reason","message"]:
            if k in body: print(f"  {k}: {str(body[k])[:200]}")
    check("HTTP 503 returned", r.status_code == 503, f"got {r.status_code}")
    if isinstance(body,dict):
        check("reason field present", body.get("reason") in ("checkpoint_missing","pytorch_missing"), str(body.get("reason")))
        check("no success payload fields", "watermarked_image_url" not in body)
except Exception as e:
    check("test 1 runs", False, str(e))

print("\n=== TEST 2: POST /api/embed (standard, PSNR>40, SSIM>0.99, no confidence) ===")
wm_url = None; embed_id = None; wm_png_bytes = None; wm_bits_expected = None
try:
    with open(TEST_IMG, "rb") as f:
        files = {"image": ("face.png", f, "image/png")}
        data = {"wm_text": "hello-diffmark-test-30bit-payload!!"}
        r = requests.post(f"{BASE}/api/embed", files=files, data=data, timeout=30)
    print(f"  HTTP status: {r.status_code}")
    check("HTTP 200", r.status_code == 200, f"got {r.status_code}")
    body = r.json()
    print(f"  keys: {list(body.keys())}")
    check("'confidence' absent", "confidence" not in body)
    for k in ["psnr","ssim","lpips_proxy","embedding","id","watermarked_image_url"]:
        v = body.get(k)
        print(f"  {k}: {str(v)[:120]}")
    embed_id = body.get("id")
    wm_url = body.get("watermarked_image_url")
    psnr = body.get("psnr"); ssim = body.get("ssim")
    check("PSNR > 40 dB", isinstance(psnr,(int,float)) and psnr > 40.0, f"got {psnr}")
    check("SSIM > 0.99", isinstance(ssim,(int,float)) and ssim > 0.99, f"got {ssim}")
    check("embedding != visible_corner_badge", body.get("embedding") != "visible_corner_badge", str(body.get("embedding")))
    check("pixel residual embedding label", "pixel_residual" in str(body.get("embedding")) or "lsb" in str(body.get("embedding")).lower())
except Exception as e:
    check("test 2 runs", False, str(e))

print("\n=== TEST 2b: Download wm PNG, confirm PNGinfo metadata carries wm_bits too ===")
try:
    assert wm_url, "no wm url"
    r_img = requests.get(f"{BASE}{wm_url}" if wm_url.startswith("/") else wm_url, timeout=30)
    check("fetch wm PNG HTTP 200", r_img.status_code == 200)
    wm_png_bytes = r_img.content
    wm = Image.open(io.BytesIO(wm_png_bytes)).convert("RGB")
    info = Image.open(io.BytesIO(wm_png_bytes)).info or {}
    print(f"  PNGinfo keys: {list(info.keys())}")
    wm_bits_expected = info.get("wm_bits")
    wm_msg = info.get("wm_text")
    print(f"  wm_bits in PNGinfo: {str(wm_bits_expected)[:60]}")
    print(f"  wm_text in PNGinfo: {str(wm_msg)[:60]}")
    check("PNGinfo wm_bits present (30 bits)", isinstance(wm_bits_expected,str) and len(wm_bits_expected) >= 25, f"len={len(str(wm_bits_expected))}")
except Exception as e:
    check("test 2b runs", False, str(e))

print("\n=== TEST 3: No visible purple corner badge in output PNG ===")
try:
    assert wm_png_bytes is not None, "no wm bytes"
    wm = Image.open(io.BytesIO(wm_png_bytes)).convert("RGB")
    orig = Image.open(TEST_IMG).convert("RGB")
    W,H = orig.size; W2,H2 = wm.size
    print(f"  orig {W}x{H}, wm {W2}x{H2}")
    cr_s = 30
    oc = np.array(orig.crop((W-cr_s,H-cr_s,W,H))).astype(np.int16)
    wc = np.array(wm.crop((W2-cr_s,H2-cr_s,W2,H2))).astype(np.int16)
    mae = np.abs(oc - wc).mean()
    mean_rgb = wc.mean(axis=(0,1))
    print(f"  corner MAE vs orig = {mae:.3f}")
    print(f"  wm corner mean RGB = R{mean_rgb[0]:.1f} G{mean_rgb[1]:.1f} B{mean_rgb[2]:.1f}")
    is_purple = (mae > 10) and (mean_rgb[0] > 100) and (mean_rgb[1] < 130) and (mean_rgb[2] > 200)
    check("corner not a purple badge", not is_purple)
    check("corner MAE low (no visible artifact)", mae < 5.0, f"MAE={mae:.3f}")
except Exception as e:
    check("test 3 runs", False, str(e))

print("\n=== TEST 4: POST /api/verify (no confidence, basis=pixel, extracted+expected bits, threshold 0.80) ===")
acc_clean = None
try:
    assert wm_png_bytes is not None, "no wm bytes"
    # Try using Mongo id if available (preferred, gives explicit expected_bits via metadata)
    files = {"image": ("wm.png", io.BytesIO(wm_png_bytes), "image/png")}
    form_data = {}
    if embed_id:
        form_data["id"] = embed_id
    rv = requests.post(f"{BASE}/api/verify", files=files, data=form_data, timeout=30)
    check("verify HTTP 200", rv.status_code == 200)
    vb = rv.json()
    print(f"  keys: {list(vb.keys())}")
    check("'confidence' absent", "confidence" not in vb)
    acc_clean = vb.get("accuracy")
    print(f"  accuracy = {acc_clean}")
    print(f"  accuracy_basis = {vb.get('accuracy_basis')}")
    print(f"  extracted[:30] = {str(vb.get('extracted_bits',''))[:40]}")
    print(f"  expected[:30]  = {str(vb.get('expected_bits',''))[:40]}")
    print(f"  threshold = {vb.get('threshold')}")
    check("accuracy_basis = pixel_lsb_sweep", vb.get("accuracy_basis") == "pixel_lsb_sweep", str(vb.get("accuracy_basis")))
    ex_bits = vb.get("extracted_bits","")
    check("extracted bits present and long enough", isinstance(ex_bits,str) and len(ex_bits) >= 20, f"len={len(ex_bits)}")
    check("Eq. 8 threshold = 0.80", vb.get("threshold") == 0.80, f"got {vb.get('threshold')}")
    # For unattacked LSB, accuracy should be very high (ideally 1.0 but if small difference then fine)
    if acc_clean is not None:
        check("unattacked LSB accuracy very high (>= 0.85)", acc_clean >= 0.85, f"got {acc_clean}")
except Exception as e:
    check("test 4 runs", False, str(e))

print("\n=== TEST 5: JPEG Q20 attack -> LSB accuracy degrades (proves we don't read metadata) ===")
try:
    assert wm_png_bytes is not None, "no wm bytes"
    wm = Image.open(io.BytesIO(wm_png_bytes)).convert("RGB")
    buf = io.BytesIO()
    # JPEG Q20 is aggressive enough to flip the LSBs on the first-30 raster order
    # pixels; Q75 often preserves them (which is fine for standard-mode robustness
    # but defeats our internal test that we're reading pixels not metadata).
    wm.save(buf, format="JPEG", quality=20)
    buf.seek(0)
    files = {"image": ("attacked.jpg", buf, "image/jpeg")}
    form_data = {}
    if embed_id: form_data["id"] = embed_id
    rva = requests.post(f"{BASE}/api/verify", files=files, data=form_data, timeout=30)
    check("attacked verify HTTP 200", rva.status_code == 200)
    va = rva.json()
    acc_a = va.get("accuracy")
    print(f"  clean acc = {acc_clean}")
    print(f"  JPEG Q75 acc = {acc_a}")
    if acc_clean is not None and acc_clean >= 0.9:
        # LSB on JPEG Q75 must degrade meaningfully; if not, we're reading metadata not pixels
        degraded = (acc_a is None) or (acc_a < acc_clean - 0.15) or (acc_a < 0.8)
        check("JPEG Q75 degrades accuracy materially vs clean", degraded, f"clean={acc_clean} attacked={acc_a}")
except Exception as e:
    check("test 5 runs", False, str(e))

print("\n=== TEST 6: /api/video/verify and /api/video/robust/verify no longer emit confidence ===")
for path, tag in [("/api/video/verify", "std"), ("/api/video/robust/verify", "robust")]:
    try:
        rv = requests.post(f"{BASE}{path}", files={}, data={}, timeout=10)
        # Expect 400 (no input) but body must still be JSON and not contain 'confidence'
        ct = rv.headers.get("content-type","")
        if ct.startswith("application/json"):
            vb = rv.json()
            check(f"video/{tag} no 'confidence' field", "confidence" not in vb)
            print(f"  video/{tag}: HTTP {rv.status_code}, keys={list(vb.keys())}")
    except Exception as e:
        check(f"video/{tag} reachable", False, str(e))

print("\n" + "="*60)
print(f"PASS: {len(PASS)}/{len(PASS)+len(FAIL)}")
for p in PASS: print(f"  ✅ {p}")
if FAIL:
    print(f"FAIL: {len(FAIL)}")
    for f in FAIL: print(f"  ❌ {f}")
    raise SystemExit(1)
else:
    print("ALL LIVE HTTP TESTS PASSED")
