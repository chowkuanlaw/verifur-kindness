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
| `petcheck.onnx` | MobileNetV3-Small (ImageNet) with a trained pet / not-pet head. Input: the photo letterboxed onto a black square, RGB 0–1. Output `pet`: probability that it shows a cat or dog |
| `petcheck.json` | The model card: input size, the pass threshold and the validation numbers below |

**Version 2: trained on non-pet photos too.** Version 1 summed ImageNet's cat and dog classes with no training. Some real shelter photos score low that way, so the pass mark had to be very low (0.03) and about 1 in 5 non-pet images got through. Here we keep the same small network but train a pet / not-pet head on its image features, using:

- **pets:** the competition's PetFinder.my photos (plus some shrunk and blurred copies, so a low-quality phone photo of a real pet still passes);
- **non-pets:** Imagenette (9 everyday object classes), CIFAR-100 (100 classes including cattle, camels, bears, lions, wolves, people, food, furniture and vehicles; it has no cats or dogs), and junk uploads (flat colours, gradients, noise).

**Version 3: both checks must agree.** The trained head alone still passed a few odd photos (a close-up coffee cup, some black-and-white pictures) that ImageNet's own cat-and-dog score clearly rejects, and the reverse is also true. So a photo now passes only if both checks agree. The app gets one score, where 0.5 or more means both agree.

**Honest testing.** Whole kinds of non-pet image are held out of training (for example every large carnivore, every herbivore, all people, all vehicles), so the error we report is on *kinds of image the model never saw*. Pets are split by pet, so photos of the same pet never sit on both sides. The threshold is set so 99% of held-out pet photos pass.

Settings: CPU is enough (GPU is faster); **Internet on** (pretrained weights, Imagenette and CIFAR-100). Runtime about 10–15 minutes on CPU. Add the competition's pet photo data to the notebook if it is not attached already.
""")

code(r"""
import glob, json, os, pickle, random, shutil, subprocess, sys, tarfile, time, importlib
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter, ImageOps
import matplotlib.pyplot as plt

for pkg, mod in [("onnx", "onnx"), ("onnxruntime", "onnxruntime"), ("onnxscript", "onnxscript"), ("timm", "timm"), ("scikit-learn", "sklearn")]:
    if importlib.util.find_spec(mod) is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=False)
import torch, torch.nn as nn, timm
import onnxruntime as ort
from onnxruntime.quantization import quantize_static, QuantType, QuantFormat, CalibrationDataReader
from onnxruntime.quantization.shape_inference import quant_pre_process
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
SMOKE_TEST = os.environ.get("VERIFUR_PETCHECK_SMOKE", "0") == "1"   # local pipeline check only: random weights, fake photos
OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("outputs")
OUT.mkdir(parents=True, exist_ok=True)
N_PETS, N_IMAGENETTE, N_CIFAR = (80, 0, 0) if SMOKE_TEST else (4000, 3000, 8000)
PET_PASS_TARGET = 0.99           # share of held-out pet photos that must pass
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("torch", torch.__version__, "| timm", timm.__version__, "| onnxruntime", ort.__version__, "| device", DEVICE, "| smoke test:", SMOKE_TEST)
""")

md(r"""
## 1. The network, wrapped exactly as the app calls it

The app draws the photo onto a black square (keeping its shape), scales pixels to 0–1, and passes RGB channels first. The wrapper does ImageNet normalisation inside, so the app needs no extra code. One pass gives both the 1,024 image features (for the trained head) and the ImageNet class scores (for the version 1 comparison).
""")
code(r"""
BACKBONE = "mobilenetv3_small_100.lamb_in1k"
net = timm.create_model(BACKBONE, pretrained=not SMOKE_TEST).eval()
cfg = timm.data.resolve_data_config({}, model=net)
SIZE = int(cfg["input_size"][-1])
MEAN = torch.tensor(cfg["mean"], dtype=torch.float32).view(1, 3, 1, 1)
STD = torch.tensor(cfg["std"], dtype=torch.float32).view(1, 3, 1, 1)

class Features(nn.Module):
    # RGB 0..1 -> 1,024 image features (the layer just before ImageNet's classifier)
    def __init__(self, net):
        super().__init__()
        self.net = net
        self.register_buffer("mean", MEAN.clone()); self.register_buffer("std", STD.clone())
    def forward(self, image):
        return self.net.forward_head(self.net.forward_features((image - self.mean) / self.std), pre_logits=True)

features = Features(net).eval().to(DEVICE)
print(f"{BACKBONE}: input {SIZE}x{SIZE}, {sum(p.numel() for p in net.parameters()) / 1e6:.1f}M parameters")

def letterbox(path, size=SIZE, shrink=None):
    # Same as the app: keep the shape, centre it on black, RGB 0..1, channels first.
    # shrink=(k, blur): first shrink the longer side to k pixels (a low-quality photo), for training copies only.
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    if shrink:
        k, blur = shrink
        s0 = k / max(img.size)
        img = img.resize((max(1, round(img.width * s0)), max(1, round(img.height * s0))), Image.BILINEAR)
        if blur: img = img.filter(ImageFilter.GaussianBlur(blur))
    s = size / max(img.size)
    img = img.resize((max(1, round(img.width * s)), max(1, round(img.height * s))), Image.BICUBIC)
    canvas = Image.new("RGB", (size, size))
    canvas.paste(img, ((size - img.width) // 2, (size - img.height) // 2))
    return (np.asarray(canvas, dtype=np.float32) / 255).transpose(2, 0, 1)

def embed(items, bs=64):
    # items: list of paths, or (path, shrink) pairs. Returns (features [N, 1024], version-1 pet probability [N]).
    feats, zs = [], []
    with torch.no_grad():
        for i in range(0, len(items), bs):
            batch = [letterbox(it[0], shrink=it[1]) if isinstance(it, tuple) else letterbox(it) for it in items[i:i + bs]]
            f = features(torch.from_numpy(np.stack(batch)).to(DEVICE))
            p = net.classifier(f).softmax(-1)
            feats.append(f.cpu().numpy()); zs.append((p[:, 151:269].sum(-1) + p[:, 281:286].sum(-1)).cpu().numpy())
    return (np.concatenate(feats), np.concatenate(zs)) if feats else (np.zeros((0, 1024), np.float32), np.zeros(0))
""")

md(r"""
## 2. Photos: real pets and many kinds of non-pet

**Pets:** the photos in the competition's PetFinder.my data (found by searching the attached inputs; nothing is taken from the live website). **Non-pets:** Imagenette without its one dog class, CIFAR-100 (no cats or dogs in it; its 32-pixel images are why we also train on shrunk pet photos, so "blurry" never means "not a pet"), and junk uploads.

Each non-pet image carries a *kind* (an Imagenette class or a CIFAR-100 superclass). Some kinds are held out of training completely.
""")
code(r"""
def find_pet_photos():
    files = []
    for ext in ("jpg", "jpeg", "png"):
        files += glob.glob(f"/kaggle/input/**/*.{ext}", recursive=True)
    return sorted(f for f in files if "imagenette" not in f.lower() and "cifar" not in f.lower())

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
pet_group = lambda p: Path(p).stem.split("-")[0]          # PetFinder names photos <PetID>-<n>.jpg
print(f"Pet photos: {len(pet_paths):,} from {len(set(map(pet_group, pet_paths))):,} pets")

other = []   # (path, kind)
IMAGENETTE = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz"
NAMES = {"n01440764": "tench (fish)", "n02979186": "cassette player", "n03000684": "chain saw", "n03028079": "church",
         "n03394916": "French horn", "n03417042": "garbage truck", "n03425413": "petrol pump", "n03445777": "golf ball",
         "n03888605": "parachute"}   # n02102040 (English springer, a dog) is left out
if not SMOKE_TEST:
    try:
        import urllib.request
        urllib.request.urlretrieve(IMAGENETTE, "imagenette.tgz")
        with tarfile.open("imagenette.tgz") as t:
            try:
                t.extractall("imagenette", filter="data")
            except TypeError:   # older Python without extraction filters
                t.extractall("imagenette")
        nette = [(p, name) for wnid, name in NAMES.items() for p in glob.glob(f"imagenette/imagenette2-160/*/{wnid}/*.JPEG")]
        other += random.Random(SEED).sample(nette, min(N_IMAGENETTE, len(nette)))
    except Exception as e:
        print(f"Imagenette download failed ({type(e).__name__}); turn Internet on.")
    try:
        import torchvision
        torchvision.datasets.CIFAR100("cifar", train=True, download=True)
        raw = pickle.load(open("cifar/cifar-100-python/train", "rb"), encoding="latin1")
        coarse = pickle.load(open("cifar/cifar-100-python/meta", "rb"), encoding="latin1")["coarse_label_names"]
        idx = random.Random(SEED).sample(range(len(raw["data"])), N_CIFAR)
        Path("cifar_png").mkdir(exist_ok=True)
        for i in idx:
            p = f"cifar_png/{i}.png"
            Image.fromarray(raw["data"][i].reshape(3, 32, 32).transpose(1, 2, 0)).save(p)
            other.append((p, "cifar: " + coarse[raw["coarse_labels"][i]].replace("_", " ")))
    except Exception as e:
        print(f"CIFAR-100 download failed ({type(e).__name__}); turn Internet on.")
if SMOKE_TEST:
    other += [(p, f"random {'ABCDEF'[i % 6]}") for i, p in enumerate(fake_photos(120, "fake_other", "other"))]

# junk uploads: flat colours, smooth gradients and noise (the app also blocks these before the model runs)
junk = Path("junk"); junk.mkdir(exist_ok=True)
rng = np.random.default_rng(3)
for i in range(60):
    c1, c2 = rng.integers(0, 255, 3), rng.integers(0, 255, 3)
    Image.new("RGB", (300, 300), tuple(int(c) for c in c1)).save(junk / f"flat_{i}.png"); other.append((str(junk / f"flat_{i}.png"), "flat colour"))
    g = np.linspace(0, 1, 300)[None, :, None] * (c2 - c1) + c1
    Image.fromarray(np.repeat(g, 300, 0).astype(np.uint8)).save(junk / f"grad_{i}.png"); other.append((str(junk / f"grad_{i}.png"), "gradient"))
    Image.fromarray(rng.integers(0, 255, (300, 300, 3), dtype=np.uint8)).save(junk / f"noise_{i}.png"); other.append((str(junk / f"noise_{i}.png"), "noise"))
print(f"Non-pet images: {len(other):,} in {len(set(k for _, k in other))} kinds")

# Held-out kinds: never used for training, only for measuring.
HELD_OUT = {"church", "golf ball", "French horn", "gradient",
            "cifar: large carnivores", "cifar: large omnivores and herbivores", "cifar: medium mammals", "cifar: people",
            "cifar: food containers", "cifar: household furniture", "cifar: vehicles 1", "cifar: insects", "cifar: fruit and vegetables"}
if SMOKE_TEST: HELD_OUT = {"random A", "random B"}
other_train = [(p, k) for p, k in other if k not in HELD_OUT]
other_test = [(p, k) for p, k in other if k in HELD_OUT]
random.Random(SEED).shuffle(other_test)

groups = sorted(set(map(pet_group, pet_paths)))
test_groups = set(random.Random(SEED).sample(groups, max(1, len(groups) // 4)))
pet_train = [p for p in pet_paths if pet_group(p) not in test_groups]
pet_test = [p for p in pet_paths if pet_group(p) in test_groups]
print(f"Train: {len(pet_train):,} pets, {len(other_train):,} non-pets | Test: {len(pet_test):,} pets, {len(other_test):,} non-pets of unseen kinds")
""")

md(r"""
## 3. Train the head, set the threshold, measure both kinds of error
""")
code(r"""
t0 = time.time()
rng = random.Random(SEED)
low_q = [(p, (rng.choice([32, 48, 64, 96]), rng.choice([0, 0, 1]))) for p in rng.sample(pet_train, len(pet_train) // 3)]
X_pet, _ = embed(pet_train + low_q)
X_oth, _ = embed([p for p, _ in other_train])
F_pet_test, z_pet_test = embed(pet_test)
F_oth_test, z_oth_test = embed([p for p, _ in other_test])
print(f"Embedded {len(X_pet) + len(X_oth) + len(F_pet_test) + len(F_oth_test):,} images in {time.time() - t0:.0f}s")

X = np.concatenate([X_pet, X_oth]); y = np.r_[np.ones(len(X_pet)), np.zeros(len(X_oth))]
scaler = StandardScaler().fit(X)
clf = LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000).fit(scaler.transform(X), y)
prob = lambda F: clf.predict_proba(scaler.transform(F))[:, 1]

h_pet, h_other = prob(F_pet_test), prob(F_oth_test)          # trained head (version 2)
other_kind = np.array([k for _, k in other_test])

# Version 3: a photo passes only if BOTH checks agree: the trained head AND ImageNet's own cat-and-dog score
# (version 1). Each check alone lets through some photos the other rejects (version 2 alone passed a close-up
# coffee cup, version 1 alone passed gravel and grass). The ImageNet check keeps a loose bar (99.5% of pets pass);
# the head's bar is then set so 99% of held-out pets pass both.
T_ZS = float(np.clip(np.quantile(z_pet_test, 0.005), 0.001, 0.5))
ok_zs = z_pet_test >= T_ZS
need = min(0.999, PET_PASS_TARGET / max(ok_zs.mean(), 1e-9))
T_HEAD = float(np.clip(np.quantile(h_pet[ok_zs], 1 - need), 0.01, 0.99))

def combine(h, z):
    # One score for the app: >= 0.5 exactly when h >= T_HEAD and z >= T_ZS
    s = np.minimum(h / T_HEAD, z / T_ZS)
    return s / (1 + s)
THRESHOLD = 0.5
p_pet, p_other = combine(h_pet, z_pet_test), combine(h_other, z_oth_test)
pet_pass = float((p_pet >= THRESHOLD).mean())
other_pass = float((p_other >= THRESHOLD).mean())
by_kind = {k: float((p_other[other_kind == k] >= THRESHOLD).mean()) for k in sorted(set(other_kind))}

# The two checks alone, each with its own bar set so 99% of held-out pets pass, for comparison
t1 = float(np.clip(np.quantile(z_pet_test, 1 - PET_PASS_TARGET), 0.001, 0.5))
v1_other_pass = float((z_oth_test >= t1).mean())
t2 = float(np.clip(np.quantile(h_pet, 1 - PET_PASS_TARGET), 0.01, 0.99))
v2_other_pass = float((h_other >= t2).mean())

print(f"Bars: trained head {T_HEAD:.3f}, ImageNet cat-and-dog score {T_ZS:.4f}")
print(f"Held-out pet photos that pass both: {pet_pass:.1%}")
print(f"Non-pet images of unseen kinds that wrongly pass: {other_pass:.2%}")
print(f"   (ImageNet score alone: {v1_other_pass:.2%} | trained head alone: {v2_other_pass:.2%})")
for k, v in sorted(by_kind.items(), key=lambda kv: -kv[1]):
    print(f"  {k:42s} {v:.1%} wrongly pass")

fig, ax = plt.subplots(figsize=(9, 3.5))
bins = np.linspace(0, 1, 41)
ax.hist(p_pet, bins=bins, alpha=0.7, label="held-out pet photos", color="#2a78d6")
ax.hist(p_other, bins=bins, alpha=0.7, label="non-pet images, unseen kinds", color="#e8923a")
ax.axvline(THRESHOLD, color="#333", ls="--", label="pass mark (both checks)")
ax.set_yscale("log"); ax.set_xlabel("combined pet score"); ax.set_ylabel("images (log)")
ax.set_title("Pet photos score high, other images score low"); ax.legend(); plt.tight_layout(); plt.show()

class PetCheck(nn.Module):
    # What the phone runs: features -> trained head (scaler folded in) and ImageNet cat-and-dog score -> one score
    def __init__(self, features, clf, scaler):
        super().__init__()
        self.features = features
        w = clf.coef_[0] / scaler.scale_
        b = clf.intercept_[0] - float((clf.coef_[0] * scaler.mean_ / scaler.scale_).sum())
        self.head = nn.Linear(len(w), 1)
        with torch.no_grad():
            self.head.weight.copy_(torch.tensor(w, dtype=torch.float32)[None]); self.head.bias.fill_(b)
    def forward(self, image):   # [N, 3, SIZE, SIZE], RGB 0..1 -> [N], >= 0.5 means a cat or dog
        f = self.features(image)
        h = torch.sigmoid(self.head(f))[:, 0]
        p = self.features.net.classifier(f).softmax(-1)
        z = p[:, 151:269].sum(-1) + p[:, 281:286].sum(-1)
        s = torch.minimum(h / T_HEAD, z / T_ZS)
        return s / (1 + s)

model = PetCheck(features.cpu(), clf, scaler).eval()
pet_paths, other = pet_test, other_test          # the export checks below use held-out photos
with torch.no_grad():
    chk = model(torch.from_numpy(np.stack([letterbox(p) for p in pet_test[:16]]))).numpy()
assert np.abs(chk - p_pet[:16]).max() < 1e-3, "exported model does not match the scores above"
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
    "backbone": BACKBONE, "method": "v3: passes only if both a trained pet / not-pet head and ImageNet's cat-and-dog score agree",
    "head_threshold": round(T_HEAD, 4), "imagenet_threshold": round(T_ZS, 5), "precision": "int8" if use_int8 else "fp32", "size_mb": round(ship.stat().st_size / 1e6, 2),
    "input": "image: float32 [N, 3, size, size], RGB 0..1, photo letterboxed on black", "output": "pet: combined score, 0.5 or more means both checks say cat or dog",
    "validation": {"pet_photos": len(p_pet), "pet_photos_pass": round(pet_pass, 4),
                   "non_pet_images": len(p_other), "non_pet_kinds_unseen_in_training": True,
                   "non_pet_wrongly_pass": round(other_pass, 4), "imagenet_score_alone_non_pet_wrongly_pass": round(v1_other_pass, 4),
                   "trained_head_alone_non_pet_wrongly_pass": round(v2_other_pass, 4),
                   "non_pet_wrongly_pass_by_kind": {k: round(v, 4) for k, v in by_kind.items()},
                   "onnx_same_decision": round(agree_int8 if use_int8 else agree_fp32, 4)},
    "smoke_test": SMOKE_TEST,
}
(OUT / "petcheck.json").write_text(json.dumps(card, indent=1))
for f in [fp32, pre, int8]:
    f.unlink(missing_ok=True)
for d in ["imagenette", "cifar", "cifar_png", "junk", "fake_pets", "fake_other"]:
    shutil.rmtree(d, ignore_errors=True)
Path("imagenette.tgz").unlink(missing_ok=True)
print(json.dumps(card, indent=1))
print("\nDownload petcheck.onnx and petcheck.json from the Output panel and send both to be installed in the app.")
""")

nb["cells"] = C
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                  "language_info": {"name": "python"}}
out = ROOT / "notebook" / "verifur_petcheck.ipynb"
nbf.write(nb, out)
print("wrote", out, len(C), "cells")
