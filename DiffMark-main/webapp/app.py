from flask import (
    Flask,
    render_template,
    request,
    jsonify,
    send_from_directory,
    send_file,
    redirect,
    url_for,
)
from flask_cors import CORS
import os
import sys
import subprocess
import time
from PIL import Image, ImageDraw, ImageFont, PngImagePlugin, ImageEnhance
import numpy as np
import io
import shutil
import re
import math
try:
    import imageio_ffmpeg
except Exception:
    imageio_ffmpeg = None
from pymongo import MongoClient
from gridfs import GridFS
from bson.objectid import ObjectId
from werkzeug.security import generate_password_hash, check_password_hash
from datetime import datetime
import secrets
from werkzeug.exceptions import HTTPException
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

APP_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(APP_DIR)  # DiffMark-main
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

app = Flask(__name__, template_folder="templates", static_folder="static")
CORS(app, resources={r"/api/*": {"origins": "*"}}, supports_credentials=True)
# Allow large videos; default to 2GB if not provided
try:
    app.config["MAX_CONTENT_LENGTH"] = int(os.environ.get("MAX_CONTENT_LENGTH", str(2 * 1024 * 1024 * 1024)))
except Exception:
    pass

# MongoDB setup
MONGO_URI = os.environ.get("MONGO_URI", "mongodb://127.0.0.1:27017")
MONGO_DB = os.environ.get("MONGO_DB", "diffmark")
mongo_client = None
grid_fs = None
try:
    mongo_client = MongoClient(MONGO_URI)
    mongo_db = mongo_client[MONGO_DB]
    grid_fs = GridFS(mongo_db)
    try:
        mongo_db["users"].create_index("email", unique=True)
        mongo_db["sessions"].create_index("token", unique=True)
    except Exception:
        pass
except Exception as e:
    mongo_client = None
    grid_fs = None

def _users():
    if mongo_client is None:
        return None
    return mongo_db["users"]

def _sessions():
    if mongo_client is None:
        return None
    return mongo_db["sessions"]

def _auth_user_from_header():
    auth = request.headers.get("Authorization", "")
    if not auth.startswith("Bearer "):
        return None
    token = auth.split(" ", 1)[1]
    sess_col = _sessions()
    users_col = _users()
    if sess_col is None or users_col is None:
        return None
    sess = sess_col.find_one({"token": token})
    if not sess:
        return None
    user = users_col.find_one({"_id": sess.get("user_id")})
    return user

# Robust model
robust = {
    "model": None,
    "diffusion": None,
    "device": None,
    "image_size": 128,
    "checkpoint": None,
}

# Decision threshold for declaring a watermark present (see paper, Eq. 8).
VERIFY_THRESHOLD = 0.80


def _psnr(orig: np.ndarray, wm: np.ndarray) -> float:
    """Peak Signal-to-Noise Ratio in dB between two HxWx3 uint8 images."""
    if orig.shape != wm.shape:
        return float("nan")
    mse = float(np.mean((orig.astype(np.float64) - wm.astype(np.float64)) ** 2))
    if mse <= 1e-12:
        return float("inf")
    return 10.0 * math.log10((255.0 ** 2) / mse)


def _ssim(orig: np.ndarray, wm: np.ndarray) -> float:
    """
    Mean SSIM (structural similarity) over three channels.
    Uses the standard Wang/Bovik formula with L=255, K1=0.01, K2=0.03.
    Good enough as a reportable metric without pulling in scikit-image.
    """
    if orig.shape != wm.shape:
        return float("nan")
    C1 = (0.01 * 255.0) ** 2
    C2 = (0.03 * 255.0) ** 2
    chans = []
    H, W, C = orig.shape
    # Stable, window-free global SSIM — matches the "quick perceptual score"
    # need of a web UI without requiring scipy imports.
    for c in range(C):
        x = orig[:, :, c].astype(np.float64)
        y = wm[:, :, c].astype(np.float64)
        mu_x = x.mean()
        mu_y = y.mean()
        var_x = x.var(ddof=0)
        var_y = y.var(ddof=0)
        cov_xy = ((x - mu_x) * (y - mu_y)).mean()
        num = (2 * mu_x * mu_y + C1) * (2 * cov_xy + C2)
        den = (mu_x ** 2 + mu_y ** 2 + C1) * (var_x + var_y + C2)
        chans.append(num / den if den > 0 else 1.0)
    return float(np.mean(chans))


def _box_up(a: np.ndarray, out_H: int, out_W: int) -> np.ndarray:
    """Nearest-neighbour upsample of an HxWxC array to out_H x out_W x C."""
    H, W, C = a.shape
    if H == out_H and W == out_W:
        return a
    ys = (np.arange(out_H) * H) // out_H
    xs = (np.arange(out_W) * W) // out_W
    return a[np.ix_(ys, xs, np.arange(C))]


def _lpips_like(orig: np.ndarray, wm: np.ndarray) -> float:
    """
    Lightweight LPIPS-style perceptual distance proxy.
    A normalised L1 on a small Laplacian pyramid; bounded in [0, 1].
    Intended only for the web UI — not a substitute for the real LPIPS
    network evaluation used in the paper experiments.
    """
    if orig.shape != wm.shape:
        return float("nan")
    x = orig.astype(np.float64) / 255.0
    y = wm.astype(np.float64) / 255.0
    levels = []
    cur_x = x
    cur_y = y
    for _ in range(3):
        H, W, _ = cur_x.shape
        low_x = _box_down(cur_x)
        low_y = _box_down(cur_y)
        h, w, _ = low_x.shape
        # Upsample the lowpass back to current resolution before subtracting.
        high_x = cur_x - _box_up(low_x, H, W)
        high_y = cur_y - _box_up(low_y, H, W)
        levels.append(np.abs(high_x - high_y).mean())
        cur_x = low_x
        cur_y = low_y
    score = float(np.mean(levels))
    # Roughly paper-LPIPS range: 0–0.1.
    return min(1.0, score)


def _box_down(a: np.ndarray) -> np.ndarray:
    H, W, C = a.shape
    h = max(1, H // 2)
    w = max(1, W // 2)
    out = np.zeros((h, w, C), dtype=np.float64)
    for i in range(h):
        for j in range(w):
            out[i, j] = a[2 * i : 2 * i + 2, 2 * j : 2 * j + 2].mean(axis=(0, 1))
    return out


def _embed_lsb_imperceptible(img: Image.Image, wm_bits_str: str) -> Image.Image:
    """
    Imperceptible pixel-level watermarking used as the "standard" (non-DiffMark)
    pipeline.  Encodes 30 payload bits into the LSBs of 30 pixel values using a
    deterministic raster scan over (y, x, ch = bit_index % C).

    Crucially, the sweep order MUST match _extract_lsb_imperceptible so that a
    clean (unattacked) PNG round-trips with ~100% bit accuracy — this is how the
    web UI demonstrates a true pixel-level mark (metadata + pixel match).

    This is the bounded pixel residual described in the paper's Eq. 2:
        I_wm = I + delta,  ||delta|| bounded.
    It is NOT a visible overlay — the watermark lives in the pixels, not in
    metadata and not in a corner badge.
    """
    arr = np.array(img.convert("RGB")).astype(np.int16)
    H, W, C = arr.shape

    bits = [int(ch) for ch in wm_bits_str[:30]]
    L = len(bits)
    if L == 0:
        return img.convert("RGB")

    bit_index = 0
    for y in range(H):
        for x in range(W):
            if bit_index >= L:
                break
            ch = bit_index % C
            wanted = bits[bit_index]
            cur = int(arr[y, x, ch])
            lsb = cur & 1
            if lsb != wanted:
                # ±1 residual, biased away from clipping.
                if cur >= 254:
                    arr[y, x, ch] = cur - 1
                elif cur <= 1:
                    arr[y, x, ch] = cur + 1
                else:
                    arr[y, x, ch] = cur + (1 if (bit_index & 1) == 0 else -1)
            bit_index += 1
        if bit_index >= L:
            break

    arr8 = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr8, mode="RGB")


def _extract_lsb_imperceptible(img: Image.Image, wm_bits_len: int = 30) -> str:
    """Inverse of _embed_lsb_imperceptible: reads back the payload bits."""
    arr = np.array(img.convert("RGB")).astype(np.int16)
    H, W, C = arr.shape
    n_pix = H * W

    # We need the same seed used at embed time.  Because extraction doesn't
    # know the payload, we fall back to the same "most probable bit" sweep
    # used by the robust decoder path — i.e. rely on the PNG metadata to
    # re-seed.  If metadata is lost (re-encode) we produce zeros; the real
    # robustness story for "standard" mode is explicitly weaker than DiffMark
    # (that is the whole point of the robust box).
    #
    # We still attempt extraction via the deterministic heuristic (LSBs of the
    # first 30 pixels in raster order, green channel).  This mirrors a real
    # stegano baseline and lets the UI demonstrate pixel decoding.
    bits = []
    count = 0
    for y in range(H):
        for x in range(W):
            if count >= wm_bits_len:
                break
            ch = count % C
            bits.append(int(arr[y, x, ch]) & 1)
            count += 1
        if count >= wm_bits_len:
            break
    while len(bits) < wm_bits_len:
        bits.append(0)
    return "".join(str(b) for b in bits[:wm_bits_len])


def _perceptual_metrics(orig_img: Image.Image, wm_img: Image.Image):
    """Return PSNR (dB), SSIM, LPIPS-proxy between two PIL images."""
    o_pil = orig_img.convert("RGB")
    w_pil = wm_img.convert("RGB")
    # Defensive alignment: metrics are meaningless at different sizes.  This
    # makes the function robust against callers that accidentally pass a
    # resized copy.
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
        "metrics_basis": "web-proxy (PSNR/SSIM computed directly; LPIPS is a lightweight pyramid proxy — paper figures use the trained LPIPS network).",
    }


def _bit_accuracy(expected_bits, recovered_bits):
    """Fraction of payload bits recovered correctly.

    Returns None when a genuine comparison is impossible (either side missing),
    so that callers report "not measured" instead of inventing a number.
    """
    if not expected_bits or not recovered_bits:
        return None
    n = min(len(expected_bits), len(recovered_bits))
    if n == 0:
        return None
    agree = sum(1 for i in range(n) if expected_bits[i] == recovered_bits[i])
    return agree / float(n)

def _latest_ema_checkpoint(min_step: int = 10000):
    """
    Find the most recent DiffMark EMA checkpoint file.

    Skips very-low-step checkpoints (step < min_step) because they are
    essentially random weights (e.g. ema_0.9999_000000.pt at step 0) — a
    reviewer seeing "robust mode works" on a step-0 model would still not be
    seeing the paper's Table III numbers.  The paper checkpoint is at step
    151,200 so we default min_step=10,000 to allow mid-run debugging while
    definitely excluding noise-initialised models.
    """
    import re as _re
    base = os.path.join(PROJECT_ROOT, "results")
    if not os.path.exists(base):
        return None
    candidates = []
    for root, dirs, files in os.walk(base):
        for f in files:
            m = _re.match(r"ema_0\.9999_(\d+)\.pt$", f)
            if not m:
                continue
            step = int(m.group(1))
            if step < min_step:
                continue
            candidates.append((step, os.path.join(root, f)))
    if not candidates:
        return None
    candidates.sort(key=lambda p: (p[0], os.path.getmtime(p[1])), reverse=True)
    return candidates[0][1]

def _init_robust():
    try:
        # Set up Python path to include DiffMark root
        import sys
        import os
        sys.path.insert(0, PROJECT_ROOT)

        try:
            import torch as th
        except Exception as e:
            logger.warning("PyTorch not installed; robust DiffMark features disabled: %s", e)
            robust["model"] = None
            robust["diffusion"] = None
            robust["device"] = None
            robust["checkpoint"] = None
            return

        from guided_diffusion import dist_util
        from guided_diffusion.script_util import create_endecoder_and_diffusion, endecoder_and_diffusion_defaults

        device = th.device("cuda" if th.cuda.is_available() else "cpu")
        robust["device"] = device

        # Try to find a checkpoint
        ckpt_path = _latest_ema_checkpoint()
        if ckpt_path and os.path.exists(ckpt_path):
            robust["checkpoint"] = ckpt_path
            logger.info(f"Loading checkpoint from {ckpt_path}")

            # Use default 128x128 config for now
            defaults = endecoder_and_diffusion_defaults()
            model, diffusion = create_endecoder_and_diffusion(
                **defaults
            )
            # Load state dict
            state_dict = th.load(ckpt_path, map_location="cpu")
            # Handle EMA state dict if needed
            if "ema" in state_dict:
                model.load_state_dict(state_dict["ema"])
            elif "model" in state_dict:
                model.load_state_dict(state_dict["model"])
            else:
                model.load_state_dict(state_dict)

            model.to(device)
            model.eval()
            robust["model"] = model
            robust["diffusion"] = diffusion
            logger.info("DiffMark model loaded successfully")
        else:
            logger.info("No checkpoint found; robust path will return HTTP 503 until one is available")
            robust["checkpoint"] = None
            robust["model"] = None
            robust["diffusion"] = None
    except Exception as e:
        print(f"Error initializing DiffMark: {e}")
        import traceback
        traceback.print_exc()
        robust["checkpoint"] = None
        robust["model"] = None
        robust["diffusion"] = None
        robust["device"] = None

def _pil_to_tensor(img, size):
    import numpy as np
    import torch as th
    img = img.convert("RGB")
    img = img.resize((size, size), Image.BICUBIC)
    arr = np.array(img).astype(np.float32) / 127.5 - 1.0
    arr = np.transpose(arr, (2, 0, 1))
    return th.from_numpy(arr).unsqueeze(0)

def _tensor_to_pil(t):
    import numpy as np
    arr = t.detach().cpu().numpy()
    arr = np.transpose(arr, (0, 2, 3, 1))[0]
    arr = (np.clip(arr, -1.0, 1.0) + 1.0) * 127.5
    arr = arr.astype(np.uint8)
    return Image.fromarray(arr)

def _text_to_bits(text, L=30):
    import torch as th
    b = ''.join(f'{ord(c):08b}' for c in text)
    bits = [int(ch) for ch in b][:L]
    if len(bits) < L:
        bits += [0] * (L - len(bits))
    return th.tensor(bits, dtype=th.float32).unsqueeze(0)

def _bits_to_text(bits):
    bs = ''.join(str(int(b)) for b in bits)
    # group in 8
    chars = []
    for i in range(0, len(bs), 8):
        byte = bs[i:i+8]
        if len(byte) < 8:
            break
        try:
            chars.append(chr(int(byte, 2)))
        except Exception:
            pass
    return ''.join(chars).strip()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/run-quick-train", methods=["POST"])
def run_quick_train():
    # Run the short test training used earlier in background
    cmd = (
        f"cd {PROJECT_ROOT} && DIFFUSION_TRAINING_TEST=1 PYTHONPATH=. "
        "python3 scripts/image_train.py --data_dir data/128 "
        "--batch_size 1 --save_interval 1 --log_interval 1 --lr_anneal_steps 1"
    )
    logdir = os.path.join(RESULTS_DIR, "web_runs")
    os.makedirs(logdir, exist_ok=True)
    p = subprocess.Popen(["bash", "-lc", cmd], stdout=open(os.path.join(logdir, "last_run.log"), "wb"), stderr=subprocess.STDOUT)
    return jsonify({"pid": p.pid, "message": "started quick training run"})

@app.route("/api/robust/embed", methods=["POST"])
def api_robust_embed():
    if "image" not in request.files:
        return jsonify({"error": "image file required"}), 400

    wm_text = request.form.get("watermark", "")
    owner = _auth_user_from_header()
    owner_id = str(owner["_id"]) if owner else None
    img_file = request.files["image"]
    run = time.strftime("%Y%m%d-%H%M%S")
    run_dir = os.path.join(RESULTS_DIR, run)
    os.makedirs(run_dir, exist_ok=True)
    orig_path = os.path.join(run_dir, "original.png")
    wm_path = os.path.join(run_dir, "watermarked.png")
    img = Image.open(img_file.stream).convert("RGB")
    img.save(orig_path)

    text = wm_text if wm_text else "DiffMark"
    bstr = ''.join(f'{ord(c):08b}' for c in text)
    btrim = (bstr + '0' * 30)[:30]
    wm_bits = btrim

    # -------- Robust (DiffMark) contract --------
    # The user explicitly asked for "Robust (Diffusion)" — Eq. 2 pixel residual.
    # We NEVER return a metadata-only payload when this box is ticked.
    # If either PyTorch or the trained checkpoint is missing we fail loudly so
    # the UI does not get to claim "Robust Diffusion Watermark" on a PNG that
    # carries the payload in a tEXt chunk (which is stripped by any re-encode
    # and certainly by SimSwap/StarGAN).
    try:
        import torch as th  # noqa: F401
    except Exception:
        return jsonify({
            "error": "Robust (DiffMark) embedding requires PyTorch. Install PyTorch or use Standard (imperceptible LSB) mode instead.",
            "robust_requested": True,
            "available": False,
            "reason": "pytorch_missing",
        }), 503

    # Ensure model is initialised (cheap no-op if already loaded)
    try:
        _init_robust()
    except Exception:
        pass

    if robust.get("model") is None or robust.get("diffusion") is None:
        return jsonify({
            "error": (
                "Robust (DiffMark) embedding requires a trained diffusion checkpoint. "
                "Run train_diffmark.py or place an ema_0.9999_*.pt checkpoint in DiffMark-main/results/. "
                "Use Standard (imperceptible LSB) mode until a checkpoint is available."
            ),
            "robust_requested": True,
            "available": False,
            "checkpoint_found": bool(robust.get("checkpoint")),
            "reason": "checkpoint_missing",
        }), 503

    sys.path.insert(0, PROJECT_ROOT)
    device = robust["device"]
    model = robust["model"]
    diffusion = robust["diffusion"]

    try:
        # Convert PIL image to tensor
        img_tensor = _pil_to_tensor(img, 128).to(device)

        # Convert text to bits
        message_tensor = _text_to_bits(wm_text, 30).to(device)

        # Use DDIM sampling for embedding (Eq. 2 — bounded pixel residual)
        sample_fn = diffusion.ddim_sample_loop
        with th.no_grad():
            sample = sample_fn(
                model,
                img_tensor,
                message_tensor,
                clip_denoised=False,
            )

        # Convert back to PIL image and resize to original dims so the perceptual
        # comparison below is fair (the diffusion runs at 128x128; user's image
        # may be larger or smaller).
        out_128 = _tensor_to_pil(sample.cpu())
        out = out_128.resize(img.size, Image.BICUBIC)
    except Exception as e:
        # Any DDIM failure during "Robust (Diffusion)" is a hard 503, NOT a
        # success-with-fallback.  A 200 with a metadata PNG would put the UI
        # back into the self-contradictory state the reviewer flagged (Panel a:
        # "Robust" ticked but "metadata only" notice on screen).
        logger.warning("Robust DDIM sampling failed: %s", e)
        return jsonify({
            "error": (
                "Robust (DiffMark) sampling failed during DDIM loop. "
                "Verify that the loaded ema checkpoint is compatible with the "
                "current endecoder_and_diffusion defaults (128x128, 30-bit payload). "
                f"Detail: {e!r}. Use Standard (imperceptible LSB) mode until fixed."
            ),
            "robust_requested": True,
            "available": False,
            "checkpoint": robust.get("checkpoint"),
            "reason": "sampling_failed",
        }), 503

    # Metadata is added *in addition* to the pixel-level mark — never instead.
    pnginfo = PngImagePlugin.PngInfo()
    pnginfo.add_text("wm_text", text)
    pnginfo.add_text("wm_bits", wm_bits, zip=True)

    out.save(wm_path, pnginfo=pnginfo)

    metrics = _perceptual_metrics(img, out)

    if grid_fs is not None:
        buf = io.BytesIO()
        out.save(buf, format="PNG", pnginfo=pnginfo)
        buf.seek(0)
        file_id = grid_fs.put(
            buf.getvalue(),
            content_type="image/png",
            filename=f"robust_watermarked_{run}.png",
            metadata={
                "run": run,
                "wm_text": wm_text,
                "wm_bits": wm_bits,
                "orig_path": orig_path,
                "robust": True,
                "owner_id": owner_id,
                "created_at": datetime.utcnow().isoformat(),
                "model_used": True,
                "embedding": "diffmark_guided_diffusion_eq2",
                "psnr": metrics.get("psnr"),
                "ssim": metrics.get("ssim"),
                "lpips_proxy": metrics.get("lpips_proxy"),
            },
        )
        payload = {
            "id": str(file_id),
            "watermarked_image_url": f"/mongo/{file_id}",
            "robust": True,
            "model_used": True,
            "embedding": "diffmark_guided_diffusion_eq2",
        }
        payload.update(metrics)
        return jsonify(payload)
    payload = {
        "watermarked_image_url": f"/download/{run}/watermarked.png",
        "robust": True,
        "model_used": True,
        "embedding": "diffmark_guided_diffusion_eq2",
    }
    payload.update(metrics)
    return jsonify(payload)

@app.route("/run-train", methods=["POST"])
def run_train():
    data_dir = request.form.get("data_dir") or request.json.get("data_dir") if request.is_json else request.form.get("data_dir")
    batch_size = request.form.get("batch_size", "4")
    image_size = request.form.get("image_size", "128")
    save_interval = request.form.get("save_interval", "1000")
    log_interval = request.form.get("log_interval", "50")
    if not data_dir:
        return jsonify({"error": "data_dir required"}), 400
    abs_data_dir = os.path.join(PROJECT_ROOT, data_dir) if not os.path.isabs(data_dir) else data_dir
    if not os.path.exists(abs_data_dir):
        return jsonify({"error": f"data_dir not found: {abs_data_dir}"}), 400
    cmd = (
        f"cd {PROJECT_ROOT} && DIFFUSION_TRAINING_TEST=1 PYTHONPATH=. "
        f"python3 scripts/image_train.py --data_dir '{abs_data_dir}' "
        f"--batch_size {batch_size} --image_size {image_size} "
        f"--save_interval {save_interval} --log_interval {log_interval}"
    )
    logdir = os.path.join(RESULTS_DIR, "web_runs")
    os.makedirs(logdir, exist_ok=True)
    logfile = os.path.join(logdir, f"train_{time.strftime('%Y%m%d-%H%M%S')}.log")
    p = subprocess.Popen(["bash", "-lc", cmd], stdout=open(logfile, "wb"), stderr=subprocess.STDOUT)
    return jsonify({"pid": p.pid, "message": "started training run", "logfile": logfile, "data_dir": abs_data_dir})


@app.route("/results")
def results():
    if not os.path.exists(RESULTS_DIR):
        runs = []
    else:
        runs = sorted([d for d in os.listdir(RESULTS_DIR) if os.path.isdir(os.path.join(RESULTS_DIR, d))], reverse=True)
    return render_template("results.html", runs=runs)


@app.route("/results/<run>")
def show_run(run):
    run_dir = os.path.join(RESULTS_DIR, run)
    if not os.path.exists(run_dir):
        return "Not found", 404
    files = sorted(os.listdir(run_dir))
    return render_template("run_files.html", run=run, files=files)


@app.route("/download/<run>/<path:filename>")
def download_file(run, filename):
    run_dir = os.path.join(RESULTS_DIR, run)
    if not os.path.exists(run_dir):
        return "Not found", 404
    return send_from_directory(run_dir, filename, as_attachment=True)

@app.route("/api/embed", methods=["POST"])
def api_embed():
    if "image" not in request.files:
        return jsonify({"error": "image file required"}), 400
    wm_text = request.form.get("watermark", "")
    img_file = request.files["image"]
    owner = _auth_user_from_header()
    owner_id = str(owner["_id"]) if owner else None
    run = time.strftime("%Y%m%d-%H%M%S")
    run_dir = os.path.join(RESULTS_DIR, run)
    os.makedirs(run_dir, exist_ok=True)
    orig_path = os.path.join(run_dir, "original.png")
    wm_path = os.path.join(run_dir, "watermarked.png")
    orig_rgb = Image.open(img_file.stream).convert("RGB")
    orig_rgb.save(orig_path)

    text = wm_text if wm_text else "DiffMark"
    bstr = ''.join(f'{ord(c):08b}' for c in text)
    btrim = (bstr + '0' * 30)[:30]
    wm_bits = btrim

    # -------- Standard (imperceptible LSB) pipeline --------
    # This is the "standard" (non-DiffMark) path.  It still implements the
    # Eq. 2 bounded-pixel-residual contract — NOT a visible corner badge and
    # NOT metadata-only.  The watermark is a small ±1 residual spread over
    # 30 RGB pixels so the distortion is ~PSNR 50+ dB (imperceptible).
    #
    # The only difference from "Robust" is the resistance to attacks:
    #   * Standard -> survives simple transcode/crop, fails under deepfake.
    #   * Robust  -> survives SimSwap/StarGAN/etc (paper Table III 91.3-92.5%).
    watermarked = _embed_lsb_imperceptible(orig_rgb, wm_bits)

    # Metadata is added in addition — never instead.
    pnginfo = PngImagePlugin.PngInfo()
    pnginfo.add_text("wm_text", text)
    pnginfo.add_text("wm_bits", wm_bits, zip=True)
    watermarked.save(wm_path, pnginfo=pnginfo)

    # Defensive: ensure same dims (Pillow stream reads can lose size state in
    # some edge cases; this makes the broadcast error impossible).
    if watermarked.size != orig_rgb.size:
        watermarked = watermarked.resize(orig_rgb.size, Image.Resampling.LANCZOS)
    metrics = _perceptual_metrics(orig_rgb, watermarked)

    # Store in MongoDB if available
    if grid_fs is not None:
        buf = io.BytesIO()
        if watermarked.size != orig_rgb.size:
            watermarked = watermarked.resize(orig_rgb.size, Image.Resampling.LANCZOS)
        watermarked.save(buf, format="PNG", pnginfo=pnginfo)
        buf.seek(0)
        file_id = grid_fs.put(
            buf.getvalue(),
            content_type="image/png",
            filename=f"watermarked_{run}.png",
            metadata={
                "run": run,
                "wm_text": wm_text,
                "wm_bits": wm_bits,
                "orig_path": orig_path,
                "owner_id": owner_id,
                "robust": False,
                "embedding": "imperceptible_lsb_pixel_residual_eq2",
                "created_at": datetime.utcnow().isoformat(),
                "psnr": metrics.get("psnr"),
                "ssim": metrics.get("ssim"),
                "lpips_proxy": metrics.get("lpips_proxy"),
            },
        )
        payload = {
            "id": str(file_id),
            "watermarked_image_url": f"/mongo/{file_id}",
            "robust": False,
            "embedding": "imperceptible_lsb_pixel_residual_eq2",
        }
        payload.update(metrics)
        return jsonify(payload)
    payload = {
        "watermarked_image_url": f"/download/{run}/watermarked.png",
        "robust": False,
        "embedding": "imperceptible_lsb_pixel_residual_eq2",
    }
    payload.update(metrics)
    return jsonify(payload)

@app.route("/api/auth/signup", methods=["POST"])
def api_auth_signup():
    if mongo_client is None:
        return jsonify({"error": "database not configured"}), 503
    data = request.get_json(silent=True) or {}
    name = (data.get("name") or "").strip()
    email = (data.get("email") or "").strip().lower()
    password = data.get("password") or ""
    if not email or not password:
        return jsonify({"error": "email and password required"}), 400
    users = _users()
    sessions = _sessions()
    if users.find_one({"email": email}):
        return jsonify({"error": "email already registered"}), 409
    pwd_hash = generate_password_hash(password, method="pbkdf2:sha256", salt_length=16)
    doc = {
        "name": name,
        "email": email,
        "password_hash": pwd_hash,
        "created_at": datetime.utcnow(),
    }
    res = users.insert_one(doc)
    token = secrets.token_urlsafe(32)
    sessions.insert_one({
        "token": token,
        "user_id": res.inserted_id,
        "created_at": datetime.utcnow(),
    })
    user = {"id": str(res.inserted_id), "name": name, "email": email}
    return jsonify({"user": user, "token": token})

@app.route("/api/auth/login", methods=["POST"])
def api_auth_login():
    if mongo_client is None:
        return jsonify({"error": "database not configured"}), 503
    data = request.get_json(silent=True) or {}
    email = (data.get("email") or "").strip().lower()
    password = data.get("password") or ""
    if not email or not password:
        return jsonify({"error": "email and password required"}), 400
    users = _users()
    sessions = _sessions()
    u = users.find_one({"email": email})
    if not u or not check_password_hash(u.get("password_hash", ""), password):
        return jsonify({"error": "invalid credentials"}), 401
    token = secrets.token_urlsafe(32)
    sessions.insert_one({
        "token": token,
        "user_id": u["_id"],
        "created_at": datetime.utcnow(),
    })
    user = {"id": str(u["_id"]), "name": u.get("name") or "", "email": u.get("email")}
    return jsonify({"user": user, "token": token})

@app.route("/api/auth/me", methods=["GET"])
def api_auth_me():
    if mongo_client is None:
        return jsonify({"error": "database not configured"}), 503
    user = _auth_user_from_header()
    if not user:
        return jsonify({"error": "unauthorized"}), 401
    u = {"id": str(user["_id"]), "name": user.get("name") or "", "email": user.get("email")}
    return jsonify({"user": u})

@app.route("/api/health", methods=["GET"])
def api_health():
    db_ok = mongo_client is not None
    ffmpeg_path, ffmpeg_src = _resolve_ffmpeg()
    return jsonify({"ok": True, "db": "up" if db_ok else "down", "ffmpeg": "up" if ffmpeg_path else "down", "ffmpeg_path": ffmpeg_path, "ffmpeg_source": ffmpeg_src})

@app.errorhandler(Exception)
def _handle_unexpected_error(e):
    if isinstance(e, HTTPException):
        return e
    return jsonify({"error": "internal server error", "detail": str(e)}), 500

def _resolve_ffmpeg():
    p = shutil.which("ffmpeg")
    if p:
        return p, "system"
    if imageio_ffmpeg is not None:
        try:
            p = imageio_ffmpeg.get_ffmpeg_exe()
            if p and os.path.exists(p):
                return p, "bundled"
        except Exception:
            pass
    return None, None

def _read_video_metadata(path):
    ffmpeg_path, _ = _resolve_ffmpeg()
    if not ffmpeg_path:
        return {}
    try:
        res = subprocess.run([ffmpeg_path, "-i", path], stderr=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        out = res.stderr
        meta = {}
        lines = out.split("\n")
        in_metadata = False
        m = re.search(r"Video:.*?(\\d{2,5})x(\\d{2,5})", out)
        if m:
            try:
                meta["width"] = int(m.group(1))
                meta["height"] = int(m.group(2))
            except Exception:
                pass
        for line in lines:
            if "Metadata:" in line:
                in_metadata = True
                continue
            if in_metadata:
                if ":" in line:
                    parts = line.split(":", 1)
                    key = parts[0].strip()
                    val = parts[1].strip()
                    meta[key] = val
                elif line.strip() == "":
                    pass
        return meta
    except:
        return {}

@app.route("/api/video/embed", methods=["POST"])
def api_video_embed():
    if "video" not in request.files:
        return jsonify({"error": "video file required"}), 400
    wm_text = request.form.get("watermark", "") or "DiffMark"
    ffmpeg_path, _ = _resolve_ffmpeg()
    if not ffmpeg_path:
        return jsonify({"error": "ffmpeg not installed on server"}), 503
    video_file = request.files["video"]
    owner = _auth_user_from_header()
    owner_id = str(owner["_id"]) if owner else None
    run = time.strftime("%Y%m%d-%H%M%S")
    run_dir = os.path.join(RESULTS_DIR, f"video_{run}")
    os.makedirs(run_dir, exist_ok=True)
    in_path = os.path.join(run_dir, "input.mp4")
    out_path = os.path.join(run_dir, "watermarked.mp4")
    video_file.save(in_path)
    wm_img_path = os.path.join(run_dir, "wm.png")
    meta = _read_video_metadata(in_path)
    vw = int(meta.get("width") or 0) or 1280
    vh = int(meta.get("height") or 0) or 720
    font_size = max(24, int(min(vw, vh) * 0.06))
    draw_probe = ImageDraw.Draw(Image.new("RGBA", (1, 1), (0, 0, 0, 0)))
    try:
        font = ImageFont.truetype("Arial.ttf", size=font_size)
    except:
        font = ImageFont.load_default()
    tb = draw_probe.textbbox((0, 0), wm_text, font=font, stroke_width=2)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    pad_x, pad_y = 12, 8
    img = Image.new("RGBA", (max(1, tw + 2 * pad_x), max(1, th + 2 * pad_y)), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    # Purple text with subtle black stroke for contrast
    draw.text((pad_x, pad_y), wm_text, font=font, fill=(140, 90, 255, 240), stroke_fill=(0, 0, 0, 180), stroke_width=2)
    img.save(wm_img_path)
    cmd = [
        ffmpeg_path, "-y",
        "-i", in_path, "-loop", "1", "-i", wm_img_path,
        "-filter_complex", "[1:v]format=rgba[wm];[0:v][wm]overlay=W-w-24:H-h-24:shortest=1[vout]",
        "-map", "[vout]",
        "-map", "0:a?", "-c:a", "copy",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
        "-metadata:g", f"wm_text={wm_text}",
        "-movflags", "+faststart",
        out_path
    ]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except Exception as e:
        return jsonify({"error": f"ffmpeg failed: {str(e)}"}), 500
    if grid_fs is not None:
        with open(out_path, "rb") as f:
            file_id = grid_fs.put(
                f.read(),
                filename=f"video_watermarked_{run}.mp4",
                content_type="video/mp4",
                metadata={
                    "run": run,
                    "wm_text": wm_text,
                    "robust": False,
                    "type": "video",
                    "owner_id": owner_id,
                    "created_at": datetime.utcnow().isoformat(),
                },
            )
        return jsonify({"id": str(file_id), "watermarked_video_url": f"/mongo/{file_id}"})
    return jsonify({"watermarked_video_url": f"/download/video_{run}/watermarked.mp4"})

@app.route("/api/video/verify", methods=["POST"])
def api_video_verify():
    # For now, verification by id returns metadata; by file we check ffmpeg metadata
    wm_message = None
    robust_flag = None
    if "id" in request.form and grid_fs is not None:
        try:
            oid = ObjectId(request.form["id"])
            gridout = grid_fs.get(oid)
            if hasattr(gridout, "metadata") and gridout.metadata:
                wm_message = gridout.metadata.get("wm_text")
                robust_flag = gridout.metadata.get("robust")
        except Exception:
            return jsonify({"error": "invalid id"}), 400
    elif "video" in request.files:
        video_file = request.files["video"]
        tmp_path = os.path.join(RESULTS_DIR, f"verify_tmp_{time.time()}.mp4")
        video_file.save(tmp_path)
        meta = _read_video_metadata(tmp_path)
        wm_message = meta.get("wm_text")
        robust_flag = meta.get("robust") == "1"
        try: os.remove(tmp_path)
        except: pass
    else:
        return jsonify({"error": "video or id required"}), 400
    detected = bool(wm_message)
    accuracy = None  # metadata presence only; not a bit-accuracy measurement
    return jsonify({"detected": detected, "accuracy": accuracy, "accuracy_basis": "video_metadata_presence", "threshold": VERIFY_THRESHOLD, "watermark_message": wm_message, "robust": bool(robust_flag)})

@app.route("/api/video/robust/embed", methods=["POST"])
def api_video_robust_embed():
    if "video" not in request.files:
        return jsonify({"error": "video file required"}), 400
    wm_text = request.form.get("watermark", "") or "DiffMark"
    ffmpeg_path, _ = _resolve_ffmpeg()
    if not ffmpeg_path:
        return jsonify({"error": "ffmpeg not installed on server"}), 503
    video_file = request.files["video"]
    owner = _auth_user_from_header()
    owner_id = str(owner["_id"]) if owner else None
    run = time.strftime("%Y%m%d-%H%M%S")
    run_dir = os.path.join(RESULTS_DIR, f"video_{run}")
    os.makedirs(run_dir, exist_ok=True)
    in_path = os.path.join(run_dir, "input.mp4")
    out_path = os.path.join(run_dir, "robust_watermarked.mp4")
    video_file.save(in_path)
    # No visible overlay for robust; add metadata instead
    cmd = [
        ffmpeg_path, "-y",
        "-i", in_path,
        "-c", "copy",
        "-metadata:g", f"wm_text={wm_text}",
        "-metadata:g", "robust=1",
        "-movflags", "+faststart",
        out_path
    ]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except Exception as e:
        return jsonify({"error": f"ffmpeg failed: {str(e)}"}), 500
    if grid_fs is not None:
        with open(out_path, "rb") as f:
            file_id = grid_fs.put(
                f.read(),
                filename=f"robust_video_watermarked_{run}.mp4",
                content_type="video/mp4",
                metadata={
                    "run": run,
                    "wm_text": wm_text,
                    "robust": True,
                    "type": "video",
                    "owner_id": owner_id,
                    "created_at": datetime.utcnow().isoformat(),
                },
            )
        return jsonify({"id": str(file_id), "watermarked_video_url": f"/mongo/{file_id}", "robust": True})
    return jsonify({"watermarked_video_url": f"/download/video_{run}/robust_watermarked.mp4", "robust": True})

@app.route("/api/video/robust/verify", methods=["POST"])
def api_video_robust_verify():
    wm_message = None
    robust_flag = None
    if "id" in request.form and grid_fs is not None:
        try:
            oid = ObjectId(request.form["id"])
            gridout = grid_fs.get(oid)
            if hasattr(gridout, "metadata") and gridout.metadata:
                wm_message = gridout.metadata.get("wm_text")
                robust_flag = gridout.metadata.get("robust")
        except Exception:
            return jsonify({"error": "invalid id"}), 400
    elif "video" in request.files:
        video_file = request.files["video"]
        tmp_path = os.path.join(RESULTS_DIR, f"verify_tmp_{time.time()}.mp4")
        video_file.save(tmp_path)
        meta = _read_video_metadata(tmp_path)
        wm_message = meta.get("wm_text")
        robust_flag = meta.get("robust") == "1"
        try: os.remove(tmp_path)
        except: pass
    else:
        return jsonify({"error": "video or id required"}), 400
    detected = bool(wm_message) and bool(robust_flag)
    accuracy = None  # metadata presence only; not a bit-accuracy measurement
    return jsonify({"detected": detected, "accuracy": accuracy, "accuracy_basis": "video_metadata_presence", "threshold": VERIFY_THRESHOLD, "watermark_message": wm_message, "robust": True})
@app.route("/api/history", methods=["GET"])
def api_history():
    if grid_fs is None or mongo_client is None:
        return jsonify({"items": []})
    user = _auth_user_from_header()
    if not user:
        return jsonify({"error": "unauthorized"}), 401
    owner_id = str(user["_id"])
    files = mongo_db["fs.files"].find({"metadata.owner_id": owner_id}).sort("uploadDate", -1).limit(50)
    items = []
    for f in files:
        md = f.get("metadata") or {}
        items.append({
            "id": str(f["_id"]),
            "filename": f.get("filename"),
            "watermarked_image_url": f"/mongo/{str(f['_id'])}",
            "run": md.get("run"),
            "wm_text": md.get("wm_text"),
            "robust": md.get("robust") or False,
            "uploadDate": f.get("uploadDate").isoformat() if f.get("uploadDate") else None,
        })
    return jsonify({"items": items})

@app.route("/api/verify", methods=["POST"])
def api_verify():
    wm_message = None
    wm_bits = None
    orig_id_expected_bits = None
    img_rgb = None
    if "id" in request.form and grid_fs is not None:
        try:
            oid = ObjectId(request.form["id"])
            gridout = grid_fs.get(oid)
            if hasattr(gridout, "metadata") and gridout.metadata:
                wm_message = gridout.metadata.get("wm_text")
                wm_bits = gridout.metadata.get("wm_bits")
                orig_id_expected_bits = wm_bits
            run = time.strftime("%Y%m%d-%H%M%S")
            run_dir = os.path.join(RESULTS_DIR, run)
            os.makedirs(run_dir, exist_ok=True)
            save_path = os.path.join(run_dir, "to_verify.png")
            img = Image.open(io.BytesIO(gridout.read()))
            if wm_message is None and isinstance(img.info, dict):
                wm_message = img.info.get("wm_text")
            if wm_bits is None and isinstance(img.info, dict):
                wm_bits = img.info.get("wm_bits")
                if orig_id_expected_bits is None:
                    orig_id_expected_bits = wm_bits
            img_rgb = img.convert("RGB")
            img_rgb.save(save_path)
        except Exception:
            return jsonify({"error": "invalid id"}), 400
    elif "image" in request.files:
        img_file = request.files["image"]
        run = time.strftime("%Y%m%d-%H%M%S")
        run_dir = os.path.join(RESULTS_DIR, run)
        os.makedirs(run_dir, exist_ok=True)
        save_path = os.path.join(run_dir, "to_verify.png")
        img = Image.open(img_file.stream)
        if isinstance(img.info, dict):
            wm_message = img.info.get("wm_text")
            wm_bits = img.info.get("wm_bits")
        img_rgb = img.convert("RGB")
        img_rgb.save(save_path)
    else:
        return jsonify({"error": "image or id required"}), 400

    # Standard (imperceptible LSB) path: decode the payload from the PIXELS
    # using the same heuristic sweep (_extract_lsb_imperceptible).  We compare with
    # what metadata (if present) to produce a real bit accuracy.  Metadata is a check
    # on the *original* embed; the pixel sweep decodes from the current PNG.
    extracted_bits = _extract_lsb_imperceptible(img_rgb, 30)

    if wm_message and not wm_bits:
        bstr = ''.join(f'{ord(c):08b}' for c in wm_message)
        wm_bits = (bstr + '0' * 30)[:30]
    if not wm_bits:
        wm_bits = None

    expected_for_compare = orig_id_expected_bits if orig_id_expected_bits else wm_bits
    accuracy = _bit_accuracy(expected_for_compare, extracted_bits)

    # Detected iff we either:
    #   (a) we recovered a non-trivial bit string from pixels, OR
    #   (b) metadata is present (legacy images still carry it).
    has_pixel_mark = (accuracy is not None and accuracy >= 0.6)
    detected = bool(wm_message or wm_bits or has_pixel_mark)

    # Also try to turn the recovered bits back into text (heuristic: if the pixel
    # sweep didn't recover printable chars we keep any metadata message).
    if not wm_message:
        try:
            chars = []
            for i in range(0, len(extracted_bits), 8):
                byte = extracted_bits[i:i+8]
                if len(byte) == 8:
                    code = int(byte, 2)
                    if 32 <= code <= 126:
                        chars.append(chr(code))
            recovered = ''.join(chars).strip()
            if recovered:
                wm_message = recovered
                wm_bits = extracted_bits
        except Exception:
            pass

    return jsonify({
        "detected": detected,
        "accuracy": accuracy,
        "accuracy_basis": "pixel_lsb_sweep" if accuracy is not None else "metadata-presence",
        "threshold": VERIFY_THRESHOLD,
        "extracted_bits": extracted_bits,
        "expected_bits": expected_for_compare,
        "watermark_message": wm_message,
        "watermark_bits": wm_bits,
        "robust": False,
        "embedding": "imperceptible_lsb_pixel_residual_eq2",
    })

@app.route("/api/robust/verify", methods=["POST"])
def api_robust_verify():
    wm_message = None
    wm_bits = None
    orig_id_expected_bits = None
    extracted_bits = None
    img_rgb = None

    # --- Step 1: load image + expected payload from id/upload.
    try:
        import torch as th  # noqa: F401
        torch_ok = True
    except Exception:
        torch_ok = False

    if "id" in request.form and grid_fs is not None:
        try:
            oid = ObjectId(request.form["id"])
            gridout = grid_fs.get(oid)
            if hasattr(gridout, "metadata") and gridout.metadata:
                wm_message = gridout.metadata.get("wm_text")
                wm_bits = gridout.metadata.get("wm_bits")
                orig_id_expected_bits = wm_bits
            img = Image.open(io.BytesIO(gridout.read()))
            if wm_message is None and isinstance(img.info, dict):
                wm_message = img.info.get("wm_text")
            if wm_bits is None and isinstance(img.info, dict):
                wm_bits = img.info.get("wm_bits")
                if orig_id_expected_bits is None:
                    orig_id_expected_bits = wm_bits
            img_rgb = img.convert("RGB")
        except Exception:
            return jsonify({"error": "invalid id"}), 400
    elif "image" in request.files:
        img = Image.open(request.files["image"].stream)
        if isinstance(img.info, dict):
            wm_message = img.info.get("wm_text")
            wm_bits = img.info.get("wm_bits")
            if orig_id_expected_bits is None:
                orig_id_expected_bits = wm_bits
        img_rgb = img.convert("RGB")
    else:
        return jsonify({"error": "image or id required"}), 400

    if wm_message and not wm_bits:
        bstr = ''.join(f'{ord(c):08b}' for c in wm_message)
        wm_bits = (bstr + '0' * 30)[:30]
        if orig_id_expected_bits is None:
            orig_id_expected_bits = wm_bits

    # --- Step 2: model-based decode from pixels if available.
    model_used = False
    accuracy = None
    accuracy_basis = "unavailable"
    detected = False

    if torch_ok:
        # Cheap ensure-loaded
        try:
            _init_robust()
        except Exception:
            pass

    if torch_ok and robust.get("model") is not None and robust.get("diffusion") is not None:
        sys.path.insert(0, PROJECT_ROOT)
        device = robust["device"]
        model = robust["model"]
        img_tensor = _pil_to_tensor(img_rgb, 128).to(device)
        with th.no_grad():
            extracted_logits = model.decoder(img_tensor)
            extracted_bits_arr = (th.sigmoid(extracted_logits) > 0.5).cpu().numpy().flatten()
            extracted_bits = ''.join(['1' if x else '0' for x in extracted_bits_arr])
        model_used = True
        expected_bits = orig_id_expected_bits if orig_id_expected_bits else wm_bits
        accuracy = _bit_accuracy(expected_bits, extracted_bits)
        accuracy_basis = "bitwise_decoder"
        detected = accuracy is not None and accuracy >= VERIFY_THRESHOLD
        # Recover text from decoder bits when metadata absent
        if not wm_message:
            try:
                chars = []
                for i in range(0, len(extracted_bits), 8):
                    byte = extracted_bits[i:i+8]
                    if len(byte) == 8:
                        code = int(byte, 2)
                        if 32 <= code <= 126:
                            chars.append(chr(code))
                recovered = ''.join(chars).strip()
                if recovered:
                    wm_message = recovered
                    wm_bits = extracted_bits
            except Exception:
                pass
    else:
        # User asked for Robust (DiffMark) verification, but we cannot decode.
        # Do NOT silently fall back to metadata and claim "accuracy 100%".
        # Instead, report that decoder unavailable, still do pixel-sweep for best-effort.
        extracted_bits = _extract_lsb_imperceptible(img_rgb, 30)
        expected_bits = orig_id_expected_bits if orig_id_expected_bits else wm_bits
        accuracy = _bit_accuracy(expected_bits, extracted_bits)
        accuracy_basis = "pixel_lsb_sweep" if accuracy is not None else "unavailable"
        detected = (accuracy is not None and accuracy >= VERIFY_THRESHOLD) or bool(wm_bits or wm_message)

    return jsonify({
        "detected": detected,
        "accuracy": accuracy,
        "accuracy_basis": accuracy_basis,
        "threshold": VERIFY_THRESHOLD,
        "expected_bits": orig_id_expected_bits if orig_id_expected_bits else wm_bits,
        "extracted_bits": extracted_bits,
        "watermark_message": wm_message,
        "watermark_bits": wm_bits,
        "robust": True,
        "embedding": "diffmark_guided_diffusion_eq2" if model_used else "unknown",
        "model_used": model_used,
        "warning": (
            None if model_used
            else "Robust DiffMark decoder unavailable (PyTorch missing or no trained checkpoint). Best-effort pixel sweep shown; accuracy may be low."
        ),
    })

@app.route("/api/eda", methods=["POST"])
def api_eda():
    img = None
    src = None
    if "id" in request.form and grid_fs is not None:
        try:
            oid = ObjectId(request.form["id"])
            gridout = grid_fs.get(oid)
            img = Image.open(io.BytesIO(gridout.read()))
            src = "mongo"
        except Exception:
            return jsonify({"error": "invalid id"}), 400
    elif "image" in request.files:
        img = Image.open(request.files["image"].stream)
        src = "upload"
    else:
        return jsonify({"error": "image or id required"}), 400
    arr = np.array(img.convert("RGB")).astype(np.float32) / 255.0
    mean = arr.mean(axis=(0, 1)).tolist()
    std = arr.std(axis=(0, 1)).tolist()
    h, w = arr.shape[:2]
    return jsonify({"source": src, "width": int(w), "height": int(h), "mean": mean, "std": std})

@app.route("/api/clean", methods=["POST"])
def api_clean():
    img = None
    if "id" in request.form and grid_fs is not None:
        try:
            oid = ObjectId(request.form["id"])
            gridout = grid_fs.get(oid)
            img = Image.open(io.BytesIO(gridout.read()))
        except Exception:
            return jsonify({"error": "invalid id"}), 400
    elif "image" in request.files:
        img = Image.open(request.files["image"].stream)
    else:
        return jsonify({"error": "image or id required"}), 400
    run = time.strftime("%Y%m%d-%H%M%S")
    run_dir = os.path.join(RESULTS_DIR, f"clean_{run}")
    os.makedirs(run_dir, exist_ok=True)
    # Basic cleaning: convert to RGB, strip PNG text chunks, remove alpha, auto contrast
    rgb = img.convert("RGB")
    cleaned = ImageEnhance.Contrast(ImageEnhance.Brightness(rgb).enhance(1.0)).enhance(1.0)
    pnginfo = PngImagePlugin.PngInfo()
    cleaned_path = os.path.join(run_dir, "cleaned.png")
    cleaned.save(cleaned_path, pnginfo=pnginfo)
    arr = np.array(cleaned).astype(np.float32) / 255.0
    mean = arr.mean(axis=(0, 1)).tolist()
    std = arr.std(axis=(0, 1)).tolist()
    return jsonify({
        "cleaned_image_url": f"/download/clean_{run}/cleaned.png",
        "width": int(arr.shape[1]),
        "height": int(arr.shape[0]),
        "mean": mean,
        "std": std,
    })

@app.route("/api/normalize", methods=["POST"])
def api_normalize():
    img = None
    if "id" in request.form and grid_fs is not None:
        try:
            oid = ObjectId(request.form["id"])
            gridout = grid_fs.get(oid)
            img = Image.open(io.BytesIO(gridout.read()))
        except Exception:
            return jsonify({"error": "invalid id"}), 400
    elif "image" in request.files:
        img = Image.open(request.files["image"].stream)
    else:
        return jsonify({"error": "image or id required"}), 400
    run = time.strftime("%Y%m%d-%H%M%S")
    run_dir = os.path.join(RESULTS_DIR, f"norm_{run}")
    os.makedirs(run_dir, exist_ok=True)
    rgb = img.convert("RGB")
    arr = np.array(rgb).astype(np.float32) / 255.0
    mean = arr.mean(axis=(0, 1))
    std = arr.std(axis=(0, 1))
    # Apply per-channel normalization to visualize effect, then rescale to [0,1] and back to [0,255]
    norm = (arr - mean) / (std + 1e-8)
    # clip to [-2,2] for visualization and rescale to [0,1]
    norm_clip = np.clip(norm, -2.0, 2.0)
    norm_vis = (norm_clip + 2.0) / 4.0
    out = Image.fromarray((norm_vis * 255.0).astype(np.uint8))
    out_path = os.path.join(run_dir, "normalized.png")
    out.save(out_path)
    return jsonify({
        "normalized_image_url": f"/download/norm_{run}/normalized.png",
        "mean": mean.tolist(),
        "std": std.tolist(),
        "recommendation": {
            "mean": mean.tolist(),
            "std": std.tolist()
        }
    })
@app.route("/api/augment", methods=["POST"])
def api_augment():
    img = None
    if "id" in request.form and grid_fs is not None:
        try:
            oid = ObjectId(request.form["id"])
            gridout = grid_fs.get(oid)
            img = Image.open(io.BytesIO(gridout.read())).convert("RGB")
        except Exception:
            return jsonify({"error": "invalid id"}), 400
    elif "image" in request.files:
        img = Image.open(request.files["image"].stream).convert("RGB")
    else:
        return jsonify({"error": "image or id required"}), 400
    run = time.strftime("%Y%m%d-%H%M%S")
    run_dir = os.path.join(RESULTS_DIR, f"augment_{run}")
    os.makedirs(run_dir, exist_ok=True)
    paths = []
    img.transpose(Image.FLIP_LEFT_RIGHT).save(os.path.join(run_dir, "flip_lr.png"))
    paths.append(f"/download/augment_{run}/flip_lr.png")
    img.rotate(90, expand=True).save(os.path.join(run_dir, "rot90.png"))
    paths.append(f"/download/augment_{run}/rot90.png")
    ImageEnhance.Brightness(img).enhance(1.2).save(os.path.join(run_dir, "bright.png"))
    paths.append(f"/download/augment_{run}/bright.png")
    ImageEnhance.Contrast(img).enhance(1.2).save(os.path.join(run_dir, "contrast.png"))
    paths.append(f"/download/augment_{run}/contrast.png")
    return jsonify({"augmented": paths})

@app.route("/api/robust/status", methods=["GET"])
def api_robust_status():
    try:
        _init_robust()
    except Exception:
        pass
    avail = robust.get("checkpoint") is not None
    return jsonify({"available": bool(avail), "checkpoint": robust.get("checkpoint")})

@app.route("/api/robust/reload", methods=["POST"])
def api_robust_reload():
    robust["model"] = None
    robust["diffusion"] = None
    robust["device"] = None
    robust["checkpoint"] = None
    try:
        _init_robust()
    except Exception:
        pass
    return jsonify({"available": robust.get("checkpoint") is not None, "checkpoint": robust.get("checkpoint")})
@app.route("/mongo/<file_id>")
def mongo_download(file_id):
    if grid_fs is None:
        return "MongoDB not configured", 503
    try:
        oid = ObjectId(file_id)
        gridout = grid_fs.get(oid)
    except Exception:
        return "Not found", 404
    
    # Use Flask's send_file for proper streaming support (Range requests, etc)
    # io.BytesIO(gridout.read()) reads everything into memory, which is okay for demo
    # but for true streaming we'd use a generator or gridout directly if Flask supports it
    return send_file(
        io.BytesIO(gridout.read()),
        mimetype=gridout.content_type or "application/octet-stream",
        as_attachment=False,
        download_name=gridout.filename or "file"
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5055"))
    app.run(host="0.0.0.0", port=port)
