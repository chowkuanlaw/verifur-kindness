"""Builds notebook/verifur_petcheck.ipynb: exports the cat-and-dog photo check the web app runs on the phone.

Run:  python notebook/build_petcheck_notebook.py
Local smoke test (no downloads, random weights):  VERIFUR_PETCHECK_SMOKE=1 jupyter nbconvert --execute ...
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# VeriFur Kindness: the cat-and-dog photo check

**PetFinder.my – AI Fur Good** hackathon entry. In [VeriFur Kindness](https://verifur-kindness.vercel.app), a *pet moment* (a photo of your own cat or dog) pays RM0.50 to a rescue shelter. Before it counts, the phone checks that the photo really shows a cat or dog. The photo itself never leaves the phone.

This notebook builds that check and exports the two files the app loads:

| File | What it is |
|---|---|
| `petcheck.onnx` | MobileNetV3-Small (2.5M parameters, ImageNet). Input: the photo letterboxed onto a black square, RGB 0–1. Output `pet`: probability that it shows a cat or dog |
| `petcheck.json` | The model card: input size, the pass threshold and the validation numbers below |

**How the probability is made.** ImageNet has 118 dog classes and 5 domestic-cat classes; the pet probability is their total. No training is needed, so there is nothing to overfit.

**How the threshold is set.** On real pet photos, the threshold is the level 99% of them pass. We then measure how many *non-pet* photos (Imagenette: trucks, churches, parachutes and more) would wrongly pass.

Settings: CPU is enough; **Internet on** (to download the pretrained weights and the non-pet photos). Runtime about 5 minutes. Add the competition's pet photo data to the notebook if it is not attached already.
""")

code(r"""
import glob, json, os, random, shutil, subprocess, sys, tarfile, time, importlib
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
import matplotlib.pyplot as plt

for pkg, mod in [("onnx", "onnx"), ("onnxruntime", "onnxruntime"), ("onnxscript", "onnxscript"), ("timm", "timm")]:
    if importlib.util.find_spec(mod) is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=False)
import torch, torch.nn as nn, timm
import onnxruntime as ort
from onnxruntime.quantization import quantize_static, QuantType, QuantFormat, CalibrationDataReader
from onnxruntime.quantization.shape_inference import quant_pre_process

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
SMOKE_TEST = os.environ.get("VERIFUR_PETCHECK_SMOKE", "0") == "1"   # local pipeline check only: random weights, fake photos
OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("outputs")
OUT.mkdir(parents=True, exist_ok=True)
N_PETS, N_OTHER = (60, 60) if SMOKE_TEST else (3000, 2000)
print("torch", torch.__version__, "| timm", timm.__version__, "| onnxruntime", ort.__version__, "| smoke test:", SMOKE_TEST)
""")

md(r"""
## 1. The model, wrapped exactly as the app calls it

The app draws the photo onto a black square (keeping its shape), scales pixels to 0–1, and passes RGB channels first. The wrapper does ImageNet normalisation inside, so the app needs no extra code.
""")
code(r"""
BACKBONE = "mobilenetv3_small_100.lamb_in1k"
net = timm.create_model(BACKBONE, pretrained=not SMOKE_TEST).eval()
cfg = timm.data.resolve_data_config({}, model=net)
SIZE = int(cfg["input_size"][-1])
DOG, CAT = list(range(151, 269)), list(range(281, 286))   # ImageNet: 118 dog breeds, 5 domestic cats

class PetCheck(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net
        self.register_buffer("mean", torch.tensor(cfg["mean"], dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(cfg["std"], dtype=torch.float32).view(1, 3, 1, 1))
    def forward(self, image):   # [N, 3, SIZE, SIZE], RGB 0..1 -> [N] probability of a cat or dog
        p = self.net((image - self.mean) / self.std).softmax(-1)
        return p[:, 151:269].sum(-1) + p[:, 281:286].sum(-1)

model = PetCheck(net).eval()
print(f"{BACKBONE}: input {SIZE}x{SIZE}, {sum(p.numel() for p in net.parameters()) / 1e6:.1f}M parameters")

def letterbox(path, size=SIZE):
    # Same as the app: keep the shape, centre it on black, RGB 0..1, channels first.
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    s = size / max(img.size)
    img = img.resize((max(1, round(img.width * s)), max(1, round(img.height * s))), Image.BICUBIC)
    canvas = Image.new("RGB", (size, size))
    canvas.paste(img, ((size - img.width) // 2, (size - img.height) // 2))
    return (np.asarray(canvas, dtype=np.float32) / 255).transpose(2, 0, 1)

def pet_prob(paths, bs=32):
    out = []
    with torch.no_grad():
        for i in range(0, len(paths), bs):
            out.append(model(torch.from_numpy(np.stack([letterbox(p) for p in paths[i:i + bs]]))).numpy())
    return np.concatenate(out) if out else np.zeros(0)
""")

md(r"""
## 2. Photos: real pets and real non-pets

**Pets:** the photos in the competition's PetFinder.my data (found by searching the attached inputs; nothing is taken from the live website). **Non-pets:** Imagenette, a public 10-class slice of ImageNet; we drop its one dog class (English springer), leaving 9 classes with no cats or dogs. We also add plain colours and noise, the kind of junk a cheater might upload.
""")
code(r"""
def find_pet_photos():
    files = []
    for ext in ("jpg", "jpeg", "png"):
        files += glob.glob(f"/kaggle/input/**/*.{ext}", recursive=True)
    return sorted(f for f in files if "imagenette" not in f.lower())

def fake_photos(n, folder, kind):
    # Smoke test only: stand-in images so the pipeline runs without data.
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1 if kind == "pet" else 2)
    paths = []
    for i in range(n):
        a = rng.integers(0, 255, (rng.integers(120, 400), rng.integers(120, 400), 3), dtype=np.uint8)
        p = folder / f"{kind}_{i}.jpg"; Image.fromarray(a).save(p); paths.append(str(p))
    return paths

pet_paths = [] if SMOKE_TEST else find_pet_photos()
if not pet_paths:
    print("No pet photos found under /kaggle/input." + ("" if SMOKE_TEST else " Add the competition data and re-run."))
    pet_paths = fake_photos(N_PETS, "fake_pets", "pet") if SMOKE_TEST else []
assert pet_paths, "Attach the competition's pet photo data (Add Input) and run again."
pet_paths = random.Random(SEED).sample(pet_paths, min(N_PETS, len(pet_paths)))
print(f"Pet photos: {len(pet_paths):,}")

IMAGENETTE = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz"
NAMES = {"n01440764": "tench (fish)", "n02979186": "cassette player", "n03000684": "chain saw", "n03028079": "church",
         "n03394916": "French horn", "n03417042": "garbage truck", "n03425413": "petrol pump", "n03445777": "golf ball",
         "n03888605": "parachute"}   # n02102040 (English springer, a dog) is left out
other = []
if not SMOKE_TEST:
    try:
        import urllib.request
        urllib.request.urlretrieve(IMAGENETTE, "imagenette.tgz")
        with tarfile.open("imagenette.tgz") as t:
            try:
                t.extractall("imagenette", filter="data")
            except TypeError:   # older Python without extraction filters
                t.extractall("imagenette")
        for wnid, name in NAMES.items():
            other += [(p, name) for p in glob.glob(f"imagenette/imagenette2-160/*/{wnid}/*.JPEG")]
    except Exception as e:
        print(f"Imagenette download failed ({type(e).__name__}); turn Internet on for the non-pet check.")
if not other:
    other = [(p, "random image") for p in fake_photos(N_OTHER, "fake_other", "other")] if SMOKE_TEST else []
other = random.Random(SEED).sample(other, min(N_OTHER, len(other)))
# junk uploads: flat colours and noise
junk = Path("junk"); junk.mkdir(exist_ok=True)
rng = np.random.default_rng(3)
for i in range(50):
    Image.new("RGB", (300, 300), tuple(int(c) for c in rng.integers(0, 255, 3))).save(junk / f"flat_{i}.png"); other.append((str(junk / f"flat_{i}.png"), "flat colour"))
    Image.fromarray(rng.integers(0, 255, (300, 300, 3), dtype=np.uint8)).save(junk / f"noise_{i}.png"); other.append((str(junk / f"noise_{i}.png"), "noise"))
print(f"Non-pet images: {len(other):,}")
""")

md(r"""
## 3. Set the threshold and measure both kinds of error
""")
code(r"""
t0 = time.time()
p_pet = pet_prob(pet_paths)
p_other = pet_prob([p for p, _ in other])
other_kind = np.array([k for _, k in other])
print(f"Scored {len(p_pet) + len(p_other):,} images in {time.time() - t0:.0f}s")

THRESHOLD = float(np.clip(np.quantile(p_pet, 0.01), 0.02, 0.5))
pet_pass = float((p_pet >= THRESHOLD).mean())
other_pass = float((p_other >= THRESHOLD).mean())
print(f"Threshold {THRESHOLD:.3f}")
print(f"Real pet photos that pass: {pet_pass:.1%}")
print(f"Non-pet images that wrongly pass: {other_pass:.2%}")
by_kind = {k: float((p_other[other_kind == k] >= THRESHOLD).mean()) for k in sorted(set(other_kind))}
for k, v in sorted(by_kind.items(), key=lambda kv: -kv[1]):
    print(f"  {k:18s} {v:.1%} wrongly pass")

fig, ax = plt.subplots(figsize=(9, 3.5))
bins = np.linspace(0, 1, 41)
ax.hist(p_pet, bins=bins, alpha=0.7, label="pet photos", color="#2a78d6")
ax.hist(p_other, bins=bins, alpha=0.7, label="non-pet images", color="#e8923a")
ax.axvline(THRESHOLD, color="#333", ls="--", label=f"threshold {THRESHOLD:.2f}")
ax.set_yscale("log"); ax.set_xlabel("probability of a cat or dog"); ax.set_ylabel("images (log)")
ax.set_title("Pet photos score high, other images score low"); ax.legend(); plt.tight_layout(); plt.show()
""")

md(r"""
## 4. Export for the phone

We export to ONNX, then try an 8-bit version (about 4 times smaller, faster to download on mobile data). The 8-bit model ships only if it agrees with the full model on at least 99% of pass/fail decisions; otherwise the full model ships.
""")
code(r"""
fp32, pre, int8, ship = OUT / "petcheck_fp32.onnx", OUT / "petcheck_pre.onnx", OUT / "petcheck_int8.onnx", OUT / "petcheck.onnx"
torch.onnx.export(model, torch.rand(1, 3, SIZE, SIZE), str(fp32), input_names=["image"], output_names=["pet"],
                  dynamic_axes={"image": {0: "n"}, "pet": {0: "n"}}, opset_version=17, dynamo=False)
quant_pre_process(str(fp32), str(pre))

class Calib(CalibrationDataReader):
    def __init__(self, paths, bs=8):
        self.batches = iter([{"image": np.stack([letterbox(p) for p in paths[i:i + bs]])} for i in range(0, len(paths), bs)])
    def get_next(self):
        return next(self.batches, None)

calib_paths = pet_paths[:192] + [p for p, _ in other[:64]]
quantize_static(str(pre), str(int8), Calib(calib_paths), quant_format=QuantFormat.QDQ, per_channel=True,
                weight_type=QuantType.QInt8, activation_type=QuantType.QUInt8)

check_paths = pet_paths[:300] + [p for p, _ in other[:300]]
ref = np.concatenate([p_pet[:300], p_other[:300]])
xs = np.stack([letterbox(p) for p in check_paths])
def run(path):
    s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return np.concatenate([s.run(["pet"], {"image": xs[i:i + 32]})[0] for i in range(0, len(xs), 32)])
q_fp32, q_int8 = run(fp32), run(int8)
agree_fp32 = float(((q_fp32 >= THRESHOLD) == (ref >= THRESHOLD)).mean())
agree_int8 = float(((q_int8 >= THRESHOLD) == (ref >= THRESHOLD)).mean())
print(f"ONNX full model vs PyTorch: max difference {np.abs(q_fp32 - ref).max():.1e}, same decision {agree_fp32:.1%}")
print(f"ONNX 8-bit vs PyTorch:      max difference {np.abs(q_int8 - ref).max():.3f}, same decision {agree_int8:.1%}")
assert agree_fp32 == 1.0
use_int8 = agree_int8 >= 0.99
shutil.copy(int8 if use_int8 else fp32, ship)
print(f"Shipping the {'8-bit' if use_int8 else 'full'} model: {ship.name}, {ship.stat().st_size / 1e6:.1f} MB")
""")

md(r"""
## 5. The model card
""")
code(r"""
card = {
    "file": "petcheck.onnx", "input_size": SIZE, "threshold": round(THRESHOLD, 4),
    "backbone": BACKBONE, "precision": "int8" if use_int8 else "fp32", "size_mb": round(ship.stat().st_size / 1e6, 2),
    "input": "image: float32 [N, 3, size, size], RGB 0..1, photo letterboxed on black", "output": "pet: probability of a cat or dog",
    "validation": {"pet_photos": len(p_pet), "pet_photos_pass": round(pet_pass, 4),
                   "non_pet_images": len(p_other), "non_pet_wrongly_pass": round(other_pass, 4),
                   "non_pet_wrongly_pass_by_kind": {k: round(v, 4) for k, v in by_kind.items()},
                   "onnx_same_decision": round(agree_int8 if use_int8 else agree_fp32, 4)},
    "smoke_test": SMOKE_TEST,
}
(OUT / "petcheck.json").write_text(json.dumps(card, indent=1))
for f in [fp32, pre, int8]:
    f.unlink(missing_ok=True)
print(json.dumps(card, indent=1))
print("\nDownload petcheck.onnx and petcheck.json from the Output panel and send both to be installed in the app.")
""")

nb["cells"] = C
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                  "language_info": {"name": "python"}}
out = ROOT / "notebook" / "verifur_petcheck.ipynb"
nbf.write(nb, out)
print("wrote", out, len(C), "cells")
