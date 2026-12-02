import sys, os
sys.path.insert(0, "/Users/apple/Documents/watermark/DiffMark-main/webapp")
TEST_IMG = "/Users/apple/Documents/watermark/DiffMark-main/data/256/00002.png"
os.chdir("/Users/apple/Documents/watermark/DiffMark-main/webapp")
from PIL import Image, PngImagePlugin
import io, time
import numpy as np

# Import the helper functions from app.py without running routes.
import importlib.util
spec = importlib.util.spec_from_file_location("app_mod", "/Users/apple/Documents/watermark/DiffMark-main/webapp/app.py")
app_mod = importlib.util.module_from_spec(spec)
# Don't execute flask.run - just load functions. We'll exec only up to the functions.
with open("/Users/apple/Documents/watermark/DiffMark-main/webapp/app.py") as f:
    src = f.read()
# Extract and exec just the helper functions block
lines = src.splitlines()
start = 1
end = None
for i, line in enumerate(lines, 1):
    if line.startswith("RESULTS_DIR ="):
        end = i - 1
        break
print(f"Loading lines 1..{end} (just imports + helpers)")
code_pre = "\n".join(lines[:end])
code_pre = code_pre.replace("from pymongo import MongoClient", "# stubbed MongoClient\nclass MongoClient:\n    def __init__(self,*a,**kw): pass")
code_pre = code_pre.replace("from gridfs import GridFS", "class GridFS:\n    def __init__(self,*a,**kw): pass")
code_pre = code_pre.replace("from bson.objectid import ObjectId", "class ObjectId:\n    def __init__(self,*a,**kw): pass")
ns = {"__name__":"app_mod_stub"}
exec(compile(code_pre, "/tmp/app_stub.py", "exec"), ns)
_embed = ns["_embed_lsb_imperceptible"]
_perc = ns["_perceptual_metrics"]
PngInfo = PngImagePlugin.PngInfo
# Mimic what api_embed does step by step
img_file_stream = open(TEST_IMG, "rb")
orig_rgb = Image.open(img_file_stream).convert("RGB")
print(f"orig_rgb.size = {orig_rgb.size}")   # expect (256, 256)
wm_text = "hello-diffmark-test-30bit-payload!!"
text = wm_text if wm_text else "DiffMark"
bstr = ''.join(f'{ord(c):08b}' for c in text)
btrim = (bstr + '0' * 30)[:30]
wm_bits = btrim
print(f"wm_bits = {wm_bits}, len = {len(wm_bits)}")
watermarked = _embed(orig_rgb, wm_bits)
print(f"after _embed: orig={orig_rgb.size}, wm={watermarked.size}")
pnginfo = PngInfo()
pnginfo.add_text("wm_text", text)
pnginfo.add_text("wm_bits", wm_bits, zip=True)
buf_save = io.BytesIO()
watermarked.save(buf_save, format="PNG", pnginfo=pnginfo)
buf_save.seek(0)
wm_reloaded = Image.open(buf_save).convert("RGB")
print(f"after save+reload PNG: wm_reloaded size = {wm_reloaded.size}")
if wm_reloaded.size != orig_rgb.size:
    print("SIZE MISMATCH after PNG save/reload!")
    wm_reloaded = wm_reloaded.resize(orig_rgb.size, Image.Resampling.LANCZOS)
try:
    metrics = _perc(orig_rgb, watermarked)
    print(f"metrics vs watermarked (before save): {metrics}")
except Exception as e:
    import traceback; traceback.print_exc()
try:
    metrics2 = _perc(orig_rgb, wm_reloaded)
    print(f"metrics vs wm_reloaded (after save): {metrics2}")
except Exception as e:
    import traceback; traceback.print_exc()
print("DONE")
