"""Builds notebook/verifur_realdata.ipynb: VeriFur Kindness tested on the real PetFinder.my data.

Part A trains a long-stay model on the PetFinder.my adoption data (cross-validated by rescuer, with a locked
holdout of unseen rescuers) and tests a budget-neutral "long-wait boost" for kindness rewards.
Part B tests the app's two photo checks (the cat-or-dog model and the duplicate-photo hash) on real PetFinder photos.

Run:  python notebook/build_realdata_notebook.py   (writes the notebook; it runs on Kaggle with the competition data)
"""
import json
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
C = []


def _cell(kind, s):
    cell = {"cell_type": kind, "id": uuid.uuid5(uuid.NAMESPACE_URL, f"verifur-realdata-{len(C)}").hex[:8],
            "metadata": {}, "source": s.strip("\n")}
    if kind == "code":
        cell.update(execution_count=None, outputs=[])
    C.append(cell)


md = lambda s: _cell("markdown", s)
code = lambda s: _cell("code", s)

md(r"""
# VeriFur Kindness on real PetFinder.my data: long-stay pets and photo checks

**PetFinder.my – AI Fur Good** hackathon entry. [VeriFur Kindness](https://verifur-kindness.vercel.app) lets sponsors pay rescue shelters for small acts of kindness (share a pet, post a pet moment, a myth-buster quiz, a shelter visit), and pays only for acts that its checks verify. The [main notebook](https://www.kaggle.com/code/chowkuanlaw/verifur-kindness) tests the fraud model on simulated people, because no public data records cheating on a kindness app. This notebook tests everything that *can* be tested on the competition's real data:

| Part | Question | Data |
|---|---|---|
| **A. Long-stay pets** | Which pets are likely to wait 100+ days, and does paying more for kindness toward them send more money to the pets that really wait? | PetFinder.my Adoption Prediction: 14,993 listings with their real adoption speed |
| **B1. Cat-or-dog check** | Does the exact model the app ships pass real rescue photos, and which photos does it fail? | PetFinder.my adoption photos and Pawpularity photos the model never trained on |
| **B2. Duplicate-photo check** | When someone posts an edited copy of another person's pet photo, how often does the app's hash catch it, and how often does it wrongly match two different pets? | The same real photos, with 12 kinds of edit |

**How we keep it honest.** PetFinder.my rescuers post many pets each, and pets from one rescuer share photo style, fees and descriptions, so a random split leaks. Every split here is **by rescuer** (`RescuerID`): no rescuer is on both sides. A fifth of rescuers are **locked away** before any modelling and used once at the end. Thresholds for the photo checks are set on one half of the rescuers and measured on the other half.

Settings: **Internet on** (pretrained image network and the app's model file from GitHub). CPU is enough; runtime about 25–35 minutes. The competition data must be attached (it is by default for competition notebooks).
""")

code(r"""
import glob, io, json, math, os, random, subprocess, sys, time, importlib, urllib.request, warnings
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, ImageOps, ImageEnhance, ImageDraw, ImageFilter

for pkg, mod in [("lightgbm", "lightgbm"), ("onnxruntime", "onnxruntime"), ("timm", "timm")]:
    if importlib.util.find_spec(mod) is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=False)
import lightgbm as lgb
import onnxruntime as ort
import torch, timm
from scipy.fft import dct
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline

warnings.filterwarnings("ignore", category=UserWarning)
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
torch.set_num_threads(os.cpu_count() or 4)
OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("outputs")
OUT.mkdir(parents=True, exist_ok=True)
SMOKE = False          # True = small samples, for a quick pipeline check only
N_DUP = 400 if SMOKE else 2000          # original photos in the duplicate test (half to set thresholds, half to measure)
N_PAW = 300 if SMOKE else 10000         # Pawpularity photos for the cat-or-dog check
N_OTHER = 300 if SMOKE else 10000       # non-cover adoption photos for the cat-or-dog check
RESULTS = {}

def find_dir(name, root="/kaggle/input", max_depth=4):
    # Walk only the top few folder levels (the image folders hold tens of thousands of files).
    for d, subdirs, _ in os.walk(root):
        if Path(d).name == name:
            return Path(d)
        if len(Path(d).relative_to(root).parts) >= max_depth:
            subdirs[:] = []
        else:
            subdirs[:] = [s for s in subdirs if not s.endswith(("images", "metadata", "sentiment"))]
    return None

ADOPT, PAW = find_dir("petfinder-adoption-prediction"), find_dir("petfinder-pawpularity-score")
assert ADOPT is not None and (ADOPT / "train" / "train.csv").exists(), "Attach the competition data (PetFinder.my - AI Fur Good) and run again."
TRAIN_CSV = ADOPT / "train" / "train.csv"
print("Adoption data:", ADOPT, "| Pawpularity data:", PAW)
print("lightgbm", lgb.__version__, "| onnxruntime", ort.__version__, "| torch", torch.__version__, "| timm", timm.__version__,
      "| CPUs", os.cpu_count(), "| smoke:", SMOKE)
""")

md(r"""
## Shared helpers: loading photos and one image network

Photos are decoded at reduced size (JPEG draft mode), turned upright from their camera orientation, and kept in RGB. The image network is **MobileNetV3-Small**, the same backbone the app already runs on the phone for its cat-or-dog check, so any photo feature used here could run on the phone too.
""")

code(r"""
def load(path, max_side=640):
    img = Image.open(path)
    img.draft("RGB", (max_side, max_side))
    img = ImageOps.exif_transpose(img).convert("RGB")
    s = max_side / max(img.size)
    if s < 1:
        img = img.resize((max(1, round(img.width * s)), max(1, round(img.height * s))), Image.BILINEAR)
    return img

def letterbox(img, size=224):
    # Exactly what the app does: keep the shape, centre on black, RGB 0..1, channels first.
    s = size / max(img.size)
    im = img.resize((max(1, round(img.width * s)), max(1, round(img.height * s))), Image.BICUBIC)
    canvas = Image.new("RGB", (size, size))
    canvas.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
    return (np.asarray(canvas, dtype=np.float32) / 255).transpose(2, 0, 1)

def load_many(paths, max_side=640, workers=8):
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(lambda p: load(p, max_side), paths))

NET = timm.create_model("mobilenetv3_small_100.lamb_in1k", pretrained=True).eval()
_cfg = timm.data.resolve_data_config({}, model=NET)
_MEAN = torch.tensor(_cfg["mean"]).view(1, 3, 1, 1); _STD = torch.tensor(_cfg["std"]).view(1, 3, 1, 1)

def embed_images(imgs, bs=128):
    # 1,024 image features per photo (the layer before ImageNet's classifier), L2-normalised.
    out = []
    with torch.no_grad():
        for i in range(0, len(imgs), bs):
            x = torch.from_numpy(np.stack([letterbox(im) for im in imgs[i:i + bs]]))
            f = NET.forward_head(NET.forward_features((x - _MEAN) / _STD), pre_logits=True)
            out.append(torch.nn.functional.normalize(f, dim=1).numpy())
    return np.concatenate(out) if out else np.zeros((0, 1024), np.float32)
print("Image network ready")
""")

# ------------------------------------------------------------------------------------------------ PART A
md(r"""
# Part A. Long-stay pets: who is likely to wait 100+ days?

**Target.** `AdoptionSpeed = 4` means the pet was **not adopted within 100 days** of listing. That is the group a kindness platform should help most: every extra share or visit matters more to a pet nobody is choosing.

**Why it matters for VeriFur.** Today every verified act pays the same (for example RM0.30 for a share), whichever pet it is for. If a model can tell which pets are likely to wait, VeriFur can (1) **feature** those pets in its daily challenges and (2) pay a **long-wait boost**: a larger share of the same sponsor budget for kindness toward them. The sponsor's total spend does not change.
""")

code(r"""
df = pd.read_csv(TRAIN_CSV)
df["y"] = (df["AdoptionSpeed"] == 4).astype(int)
per_rescuer = df.groupby("RescuerID").size()
print(f"{len(df):,} listings from {df.RescuerID.nunique():,} rescuers; {df.y.mean():.1%} waited 100+ days")
print(f"The largest rescuer posted {per_rescuer.max():,} listings; the top 1% of rescuers posted {per_rescuer.sort_values().iloc[-max(1, len(per_rescuer)//100):].sum() / len(df):.0%} of all listings")
print("\nShare waiting 100+ days by species:", df.groupby("Type").y.mean().rename({1: "dog", 2: "cat"}).round(3).to_dict())
print("By age band:", df.groupby(pd.cut(df.Age, [-1, 3, 12, 36, 96, 1000], labels=["0-3m", "4-12m", "1-3y", "3-8y", "8y+"])).y.mean().round(3).to_dict())
print("By photos:", df.groupby(pd.cut(df.PhotoAmt, [-1, 0, 1, 3, 100], labels=["none", "1", "2-3", "4+"])).y.mean().round(3).to_dict())
""")

md(r"""
### Features, in three groups

We split the listing's information by **who can change it**, because a payout that depends on a field invites people to game that field:

| Group | Fields | Who controls it |
|---|---|---|
| **Animal facts** | species, age, breeds (and mixed breed), sex, colours, adult size, fur length, health, number of animals, state | the animal itself (and where it is) |
| **Care and fee** | vaccinated, dewormed, sterilised, adoption fee | the rescuer, but tied to real care |
| **Listing presentation** | number of photos and videos, description length, name given, Google's sentiment of the description, Google Vision labels of the first photo, and image features of the first photo | the rescuer, freely |

The **payout weight uses animal facts only**, so a rescuer cannot raise a pet's weight by posting fewer photos or a worse description. The richer model (all groups) is still useful to rank which listings need help, and we report what the choice costs.
""")

code(r"""
def read_json(p):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return None

def sentiment(pid):
    j = read_json(ADOPT / "train_sentiment" / f"{pid}.json")
    if not j:
        return np.nan, np.nan
    d = j.get("documentSentiment", {})
    return d.get("score", np.nan), d.get("magnitude", np.nan)

PET_WORDS = ("dog", "cat", "puppy", "kitten", "mammal", "carnivoran", "whiskers")
def first_photo_meta(pid):
    j = read_json(ADOPT / "train_metadata" / f"{pid}-1.json")
    if not j:
        return np.nan, np.nan, np.nan
    labels = j.get("labelAnnotations", [])
    top = labels[0]["score"] if labels else np.nan
    petlike = float(any(any(w in l.get("description", "").lower() for w in PET_WORDS) for l in labels[:3])) if labels else np.nan
    crop = j.get("cropHintsAnnotation", {}).get("cropHints", [{}])[0].get("confidence", np.nan)
    return top, petlike, crop

with ThreadPoolExecutor(16) as ex:
    sent = list(ex.map(sentiment, df.PetID))
    meta = list(ex.map(first_photo_meta, df.PetID))
df["sent_score"], df["sent_mag"] = zip(*sent)
df["meta_top_score"], df["meta_petlike"], df["meta_crop_conf"] = zip(*meta)
desc = df.Description.fillna("")
df["desc_len"] = desc.str.len()
df["desc_words"] = desc.str.split().str.len()
df["name_given"] = df.Name.notna().astype(int)
df["mixed_breed"] = ((df.Breed2 > 0) & (df.Breed2 != df.Breed1) | (df.Breed1 == 307)).astype(int)

CAT_COLS = ["Breed1", "Breed2", "Color1", "Color2", "Color3", "State", "Gender"]
for c in CAT_COLS:
    df[c] = df[c].astype("category")
ANIMAL = ["Type", "Age", "Breed1", "Breed2", "mixed_breed", "Gender", "Color1", "Color2", "Color3", "MaturitySize",
          "FurLength", "Health", "Quantity", "State"]
CARE = ["Vaccinated", "Dewormed", "Sterilized", "Fee"]
LISTING = ["PhotoAmt", "VideoAmt", "desc_len", "desc_words", "name_given", "sent_score", "sent_mag",
           "meta_top_score", "meta_petlike", "meta_crop_conf"]
print(f"Sentiment found for {df.sent_score.notna().mean():.1%} of listings; first-photo labels for {df.meta_top_score.notna().mean():.1%}")
""")

md(r"""
**Image features of the first photo.** Each listing's first photo goes through MobileNetV3-Small (1,024 features). Inside every training fold we compress them to 16 numbers with PCA fitted on that fold's training rows only, so no information from test rescuers leaks in.
""")

code(r"""
t0 = time.time()
first = [ADOPT / "train_images" / f"{pid}-1.jpg" for pid in df.PetID]
has_photo = np.array([p.exists() for p in first])
EMB = np.zeros((len(df), 1024), np.float32)
idx = np.where(has_photo)[0]
if SMOKE:
    idx = idx[:300]
for i in range(0, len(idx), 1024):
    chunk = idx[i:i + 1024]
    EMB[chunk] = embed_images(load_many([first[j] for j in chunk], max_side=320))
df["has_photo"] = has_photo.astype(int)
print(f"Embedded {len(idx):,} first photos in {time.time() - t0:.0f}s ({(~has_photo).sum():,} listings have no photo)")
""")

md(r"""
### Locked holdout and cross-validation, both by rescuer

1. **Locked holdout:** a random 20% of rescuers (and all their pets) are set aside now and used once, at the end.
2. **Cross-validation** on the other 80%: 5 folds by rescuer, repeated with 3 different shuffles. Every model choice is made here.
3. **Calibration:** inside each training fold, a second, inner split by rescuer produces honest scores that fit a Platt correction, so a predicted 40% means about 40%.
""")

code(r"""
rng = np.random.default_rng(7)
rescuers = df.RescuerID.unique()
locked_rescuers = set(rng.choice(rescuers, size=int(0.2 * len(rescuers)), replace=False))
df["locked"] = df.RescuerID.isin(locked_rescuers).astype(int)
dev, hold = df[df.locked == 0].reset_index(drop=True), df[df.locked == 1].reset_index(drop=True)
EMB_dev, EMB_hold = EMB[df.locked.values == 0], EMB[df.locked.values == 1]
print(f"Development: {len(dev):,} pets, {dev.RescuerID.nunique():,} rescuers, {dev.y.mean():.1%} long-stay")
print(f"Locked holdout: {len(hold):,} pets, {hold.RescuerID.nunique():,} rescuers, {hold.y.mean():.1%} long-stay")

def group_folds(groups, k, seed):
    g = pd.Series(groups).astype(str)
    uniq = g.unique()
    r = np.random.default_rng(seed)
    r.shuffle(uniq)
    sizes = g.value_counts()
    load_, fold_of = np.zeros(k), {}
    for u in sorted(uniq, key=lambda u: -sizes[u]):       # largest rescuers first, each to the lightest fold
        f = int(np.argmin(load_ + r.random(k) * 1e-6)); fold_of[u] = f; load_[f] += sizes[u]
    f = g.map(fold_of).values
    return [(np.where(f != i)[0], np.where(f == i)[0]) for i in range(k)]

def ece(y, p, bins=10):
    q = pd.qcut(p, bins, labels=False, duplicates="drop")
    d = pd.DataFrame({"y": y, "p": p, "q": q}).groupby("q")
    return float((d.size() / len(y) * (d.y.mean() - d.p.mean()).abs()).sum())

def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    top = np.argsort(-p)[: max(1, int(round(0.2 * len(p))))]
    return {"ROC-AUC": roc_auc_score(y, p), "PR-AUC": average_precision_score(y, p), "Brier": brier_score_loss(y, p),
            "Log loss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)), "Calibration error (ECE)": ece(y, p),
            "Top 20% capture": y[top].sum() / max(1, y.sum()), "Long-stay rate in top 20%": y[top].mean()}
""")

code(r"""
def X_tab(d, cols):
    return d[cols].copy()

def add_photo(Xtr, Xte, Etr, Ete, k=16, seed=0):
    pca = PCA(k, random_state=seed).fit(Etr)
    ptr, pte = pca.transform(Etr), pca.transform(Ete)
    Xtr, Xte = Xtr.copy(), Xte.copy()
    for j in range(k):
        Xtr[f"img{j}"], Xte[f"img{j}"] = ptr[:, j], pte[:, j]
    return Xtr, Xte

def lgb_model(seed):
    return lgb.LGBMClassifier(n_estimators=350, learning_rate=0.03, num_leaves=15, min_child_samples=40,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=2.0,
                              cat_smooth=20, min_data_per_group=50, random_state=seed, verbose=-1)

def logit_model(cols):
    cats = [c for c in cols if c in CAT_COLS]
    nums = [c for c in cols if c not in CAT_COLS]
    pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), cats),
                             ("num", make_pipeline(StandardScaler()), nums)])
    return make_pipeline(pre, LogisticRegression(C=0.5, max_iter=3000))

def _prep(X):
    X = X.copy()
    for c in X.columns:
        if c not in CAT_COLS:
            X[c] = X[c].astype(float).fillna(X[c].astype(float).median() if X[c].notna().any() else 0)
    return X

SPECS = {
    "Constant (base rate)": dict(kind="const"),
    "Logistic: species + age": dict(kind="logit", cols=["Type", "Age"]),
    "Logistic: animal facts": dict(kind="logit", cols=ANIMAL),
    "Logistic: all listing fields": dict(kind="logit", cols=ANIMAL + CARE + LISTING),
    "Trees: animal facts (payout model)": dict(kind="lgb", cols=ANIMAL),
    "Trees: animal + care + fee": dict(kind="lgb", cols=ANIMAL + CARE),
    "Trees: all listing fields": dict(kind="lgb", cols=ANIMAL + CARE + LISTING),
    "Trees: all fields + first-photo image features": dict(kind="lgb", cols=ANIMAL + CARE + LISTING, photo=True),
}

def fit_predict(spec, dtr, dte, Etr=None, Ete=None, seed=0):
    ytr = dtr.y.values
    if spec["kind"] == "const":
        return np.full(len(dte), ytr.mean())
    Xtr, Xte = X_tab(dtr, spec["cols"]), X_tab(dte, spec["cols"])
    if spec.get("photo"):
        Xtr, Xte = add_photo(Xtr, Xte, Etr, Ete, seed=seed)
    if spec["kind"] == "logit":
        m = logit_model(list(Xtr.columns)).fit(_prep(Xtr), ytr)
        return m.predict_proba(_prep(Xte))[:, 1]
    m = lgb_model(seed).fit(Xtr, ytr, categorical_feature=[c for c in Xtr.columns if c in CAT_COLS])
    return m.predict_proba(Xte)[:, 1]

def fit_predict_calibrated(spec, dtr, dte, Etr=None, Ete=None, seed=0):
    # Platt correction fitted on inner, rescuer-grouped out-of-fold scores of the training part only.
    raw_te = fit_predict(spec, dtr, dte, Etr, Ete, seed)
    if spec["kind"] == "const":
        return raw_te
    inner = np.zeros(len(dtr))
    for a, b in group_folds(dtr.RescuerID.values, 3, seed + 100):
        inner[b] = fit_predict(spec, dtr.iloc[a], dtr.iloc[b], None if Etr is None else Etr[a], None if Etr is None else Etr[b], seed)
    lg = lambda p: np.log(np.clip(p, 1e-5, 1 - 1e-5) / (1 - np.clip(p, 1e-5, 1 - 1e-5)))
    pl = LogisticRegression(C=100).fit(lg(inner).reshape(-1, 1), dtr.y.values)
    return pl.predict_proba(lg(raw_te).reshape(-1, 1))[:, 1]

def cross_validate(spec, d, E, seeds=(0, 1, 2), k=5, splitter="group"):
    oofs = []
    for s in seeds:
        oof = np.zeros(len(d))
        folds = group_folds(d.RescuerID.values, k, s) if splitter == "group" else \
            list(StratifiedKFold(k, shuffle=True, random_state=s).split(d, d.y))
        for a, b in folds:
            oof[b] = fit_predict_calibrated(spec, d.iloc[a], d.iloc[b], E[a], E[b], s)
        oofs.append(oof)
    return oofs

t0 = time.time()
cv_rows, OOF = {}, {}
for name, spec in SPECS.items():
    oofs = cross_validate(spec, dev, EMB_dev, seeds=(0,) if SMOKE else (0, 1, 2))
    per_seed = pd.DataFrame([metrics(dev.y, o) for o in oofs])
    row = per_seed.mean().to_dict()
    row["ROC-AUC sd over shuffles"] = per_seed["ROC-AUC"].std() if len(oofs) > 1 else np.nan
    cv_rows[name], OOF[name] = row, np.mean(oofs, axis=0)
    print(f"{name:52s} ROC-AUC {row['ROC-AUC']:.4f}  ({time.time() - t0:.0f}s)")
cv_table = pd.DataFrame(cv_rows).T
cv_table.round(4)
""")

md(r"""
### What a random split would have claimed

Same model, same data, but split at random instead of by rescuer. The gap is the leak: the model learns each rescuer's style and gets credit for recognising it again.
""")

code(r"""
leak_spec = SPECS["Trees: all listing fields"]
rand = cross_validate(leak_spec, dev, EMB_dev, seeds=(0,), splitter="random")[0]
leak = pd.DataFrame({"Random split (leaks rescuers)": metrics(dev.y, rand),
                     "Split by rescuer (honest)": cv_table.loc["Trees: all listing fields"].drop("ROC-AUC sd over shuffles")}).T
RESULTS["leak_gap_auc"] = float(leak.iloc[0]["ROC-AUC"] - leak.iloc[1]["ROC-AUC"])
leak.round(4)
""")

md(r"""
### One look at the locked holdout

Each model is refitted on all development rescuers and scored once on the locked rescuers. Intervals come from 1,000 resamples **of rescuers** (a rescuer's pets stay together), which is the honest way to bootstrap clustered data.
""")

code(r"""
HOLD = {}
for name, spec in SPECS.items():
    HOLD[name] = fit_predict_calibrated(spec, dev, hold, EMB_dev, EMB_hold, seed=0)

r_codes = pd.factorize(hold.RescuerID)[0]
members = [np.where(r_codes == i)[0] for i in range(r_codes.max() + 1)]
boot_rng = np.random.default_rng(11)
BOOT = [np.concatenate([members[i] for i in boot_rng.integers(0, len(members), len(members))]) for _ in range(200 if SMOKE else 1000)]

def ci(fn):
    vals = np.array([fn(ix) for ix in BOOT])
    return np.nanpercentile(vals, 2.5), np.nanpercentile(vals, 97.5)

rows = {}
yh = hold.y.values
for name, p in HOLD.items():
    m = metrics(yh, p)
    lo, hi = ci(lambda ix: roc_auc_score(yh[ix], p[ix]) if yh[ix].min() != yh[ix].max() else np.nan) if name != "Constant (base rate)" else (0.5, 0.5)
    rows[name] = {"ROC-AUC": m["ROC-AUC"], "95% interval": f"{lo:.3f}-{hi:.3f}", "PR-AUC": m["PR-AUC"], "Brier": m["Brier"],
                  "ECE": m["Calibration error (ECE)"], "Top 20% capture": m["Top 20% capture"]}
hold_table = pd.DataFrame(rows).T
PAYOUT, BEST = "Trees: animal facts (payout model)", "Trees: all fields + first-photo image features"
RESULTS["holdout"] = {k: {kk: (float(vv) if not isinstance(vv, str) else vv) for kk, vv in v.items()} for k, v in rows.items()}
RESULTS["holdout_n_pets"], RESULTS["holdout_n_rescuers"], RESULTS["holdout_base_rate"] = len(hold), int(hold.RescuerID.nunique()), float(yh.mean())
hold_table.round(4)
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for name in ["Logistic: species + age", PAYOUT, BEST]:
    p = HOLD[name]
    q = pd.qcut(p, 10, labels=False, duplicates="drop")
    d = pd.DataFrame({"y": yh, "p": p, "q": q}).groupby("q").mean()
    axes[0].plot(d.p, d.y, "o-", label=name)
axes[0].plot([0, 1], [0, 1], "k:", lw=1); axes[0].set_xlim(0, 0.8); axes[0].set_ylim(0, 0.8)
axes[0].set_xlabel("predicted chance of waiting 100+ days"); axes[0].set_ylabel("share that really waited 100+ days")
axes[0].set_title("Calibration on the locked holdout (deciles)"); axes[0].legend(fontsize=8)
for name in ["Logistic: species + age", PAYOUT, BEST]:
    p = HOLD[name]; o = np.argsort(-p)
    axes[1].plot(np.arange(1, len(p) + 1) / len(p), np.cumsum(yh[o]) / yh.sum(), label=name)
axes[1].plot([0, 1], [0, 1], "k:", lw=1, label="random")
axes[1].set_xlabel("share of pets featured (highest predicted risk first)"); axes[1].set_ylabel("share of real long-stayers reached")
axes[1].set_title("Who gets reached when we feature the riskiest first"); axes[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(OUT / "longstay_holdout.png", dpi=110); plt.show()
""")

md(r"""
### Can a rescuer game the weight?

A model that pays more for "likely to wait" gives rescuers a reason to make a listing look worse. We take every locked-holdout listing and apply edits a rescuer could make in a minute: **one photo only, no video, a two-line description, no name**. Then we compare each pet's predicted risk before and after, for the full listing model and the animal-facts model.
""")

code(r"""
def worsen(d):
    d = d.copy()
    d["PhotoAmt"] = np.minimum(d.PhotoAmt, 1.0); d["VideoAmt"] = 0
    d["desc_len"] = np.minimum(d.desc_len, 80); d["desc_words"] = np.minimum(d.desc_words, 14)
    d["name_given"] = 0
    return d

hold_bad = worsen(hold)
game = {}
for name in ["Trees: all listing fields", PAYOUT]:
    before = HOLD[name]
    after = fit_predict_calibrated(SPECS[name], dev, hold_bad, EMB_dev, EMB_hold, seed=0)
    w_b = np.clip(before / before.mean(), 0.5, 2.0)
    w_a = np.clip(after / before.mean(), 0.5, 2.0)        # one rescuer gaming alone barely moves the average
    game[name] = {"mean risk before": before.mean(), "mean risk after edits": after.mean(),
                  "pets whose risk rose 5+ points": float((after - before > 0.05).mean()),
                  "average payout weight gain from gaming": float((w_a / w_b).mean() - 1)}
game_table = pd.DataFrame(game).T
RESULTS["gaming"] = {k: {kk: float(vv) for kk, vv in v.items()} for k, v in game.items()}
game_table.round(4)
""")

md(r"""
### Does a long-wait boost send more money to pets that really wait?

On the locked holdout we know which pets really waited 100+ days, so we can measure where sponsor money would have gone. Assumption: verified kindness acts are spread evenly across the pets a challenge features (the app chooses which pets appear in each day's challenges).

- **Flat pricing (today):** every act pays the same, so money follows the featured pets evenly.
- **Long-wait boost:** each act's price is multiplied by the pet's predicted risk divided by the average risk, capped between 0.5× and 2×, then rescaled so the **average price and the sponsor's total spend are unchanged**.
- **Feature the riskiest third:** challenges show the third of pets with the highest predicted risk.

The boost uses the **animal-facts model** (it cannot be gamed by editing a listing). The last rows show the richer model for comparison.
""")

code(r"""
def boost_weights(p, lo=0.5, hi=2.0):
    w = np.clip(p / p.mean(), lo, hi)
    return w / w.mean()

def money_share(y, w):
    return float((w * y).sum() / w.sum())

def scenarios(p):
    top = p >= np.quantile(p, 2 / 3)
    return {"Flat pricing, all pets featured": lambda ix: money_share(yh[ix], np.ones(len(ix))),
            "Long-wait boost, all pets featured": lambda ix: money_share(yh[ix], boost_weights(p[ix])),
            "Flat pricing, riskiest third featured": lambda ix: money_share(yh[ix][top[ix]], np.ones(top[ix].sum())),
            "Boost + riskiest third featured": lambda ix: money_share(yh[ix][top[ix]], boost_weights(p[ix][top[ix]]))}

all_ix = np.arange(len(hold))
money_rows = {}
for model_name in [PAYOUT, BEST]:
    for sc, fn in scenarios(HOLD[model_name]).items():
        if model_name != PAYOUT and sc.startswith("Flat pricing, all"):
            continue
        lo, hi = ci(fn)
        label = sc if model_name == PAYOUT else f"{sc} (all-fields model)"
        v = fn(all_ix)
        money_rows[label] = {"Share of money to pets that really waited 100+ days": v,
                             "RM per RM1,000 of sponsor money": 1000 * v, "95% interval (RM)": f"{1000 * lo:.0f}-{1000 * hi:.0f}"}
money_table = pd.DataFrame(money_rows).T
RESULTS["money"] = {k: {kk: (float(vv) if not isinstance(vv, str) else vv) for kk, vv in v.items()} for k, v in money_rows.items()}
w = boost_weights(HOLD[PAYOUT])
RESULTS["boost_weight_range"] = [float(w.min()), float(w.max())]
RESULTS["boost_share_at_cap"] = {"low": float((w <= w.min() + 1e-9).mean()), "high": float((w >= w.max() - 1e-9).mean())}
money_table
""")

md(r"""
**Who gets the boost.** A boost is only acceptable if it does not quietly penalise whole groups of animals. The table shows, for the locked holdout, the average payout multiplier and the real long-stay rate by species and age band. A multiplier above 1 should line up with a higher real long-stay rate.
""")

code(r"""
hb = hold.assign(weight=boost_weights(HOLD[PAYOUT]),
                 species=hold.Type.map({1: "dog", 2: "cat"}),
                 age_band=pd.cut(hold.Age, [-1, 3, 12, 36, 96, 1000], labels=["0-3 months", "4-12 months", "1-3 years", "3-8 years", "8+ years"]))
fair = pd.concat([hb.groupby("species", observed=True).agg(pets=("y", "size"), real_long_stay=("y", "mean"), avg_multiplier=("weight", "mean")),
                  hb.groupby("age_band", observed=True).agg(pets=("y", "size"), real_long_stay=("y", "mean"), avg_multiplier=("weight", "mean"))])
fair.round(3)
""")

md(r"""
### Export the payout model for the app

The app needs a small model it can run on a server with no machine-learning library. We export two versions trained on **all** rescuers (development + holdout, now that testing is done): the tree model as LightGBM's own JSON, and the logistic regression on animal facts as plain coefficients. The app uses whichever is simpler unless the trees are clearly better on the holdout.
""")

code(r"""
full = pd.concat([dev, hold], ignore_index=True)
spec = SPECS[PAYOUT]
m = lgb_model(0).fit(X_tab(full, spec["cols"]), full.y.values, categorical_feature=[c for c in spec["cols"] if c in CAT_COLS])
(OUT / "longstay_trees.json").write_text(json.dumps(m.booster_.dump_model()))
lr = logit_model(ANIMAL).fit(_prep(X_tab(full, ANIMAL)), full.y.values)
ct, clf = lr[0], lr[1]
names = list(ct.get_feature_names_out())
scaler = ct.named_transformers_["num"][0]
card = {"target": "not adopted within 100 days (AdoptionSpeed = 4)", "trained_on_listings": len(full),
        "base_rate": float(full.y.mean()), "intercept": float(clf.intercept_[0]),
        "coefficients": {n: float(c) for n, c in zip(names, clf.coef_[0])},
        "numeric_mean": dict(zip(scaler.feature_names_in_, map(float, scaler.mean_))),
        "numeric_scale": dict(zip(scaler.feature_names_in_, map(float, scaler.scale_))),
        "boost": {"multiplier": "clip(risk / average risk of featured pets, 0.5, 2.0), rescaled to average 1"},
        "holdout_roc_auc": {"logistic_animal_facts": RESULTS["holdout"]["Logistic: animal facts"]["ROC-AUC"],
                            "trees_animal_facts": RESULTS["holdout"][PAYOUT]["ROC-AUC"]}}
(OUT / "longstay_logistic.json").write_text(json.dumps(card, indent=1))
print(f"Saved longstay_trees.json ({(OUT / 'longstay_trees.json').stat().st_size / 1e3:.0f} KB) and longstay_logistic.json "
      f"({(OUT / 'longstay_logistic.json').stat().st_size / 1e3:.0f} KB, {len(names)} coefficients)")
""")

md(r"""
### The boost for the app's demo pets

The live demo's eight pets are fictional, so we describe each one with the same animal facts a PetFinder.my listing has and score them with the payout model above (trained on all rescuers). Each pet's multiplier is its long-stay risk divided by the average risk of the featured pets, clipped to 0.5–2 and rescaled so the multipliers average 1: the sponsor's total budget does not change, it only leans toward pets likely to wait longest. The app reads `demo_pet_boost.json`.
""")

code(r"""
# Codes follow the competition's label files: Type 1 dog, 2 cat; Gender 1 male, 2 female; Color 1 black, 2 brown, 3 golden,
# 5 cream, 6 gray, 7 white; MaturitySize 1 small, 2 medium, 3 large; FurLength 1 short; Health 1 healthy, 2 minor injury;
# Breed1 266 domestic short hair, 307 mixed breed; State 41326 Selangor, 41327 Pulau Pinang. Age is in months.
DEMO = pd.DataFrame([
    dict(pet="comot",  Type=2, Age=24, Breed1=266, Breed2=0, Gender=1, Color1=3, Color2=0, Color3=0, MaturitySize=2, FurLength=1, Health=1, Quantity=1, State=41326),
    dict(pet="tompok", Type=2, Age=8,  Breed1=266, Breed2=0, Gender=2, Color1=7, Color2=1, Color3=0, MaturitySize=1, FurLength=1, Health=1, Quantity=1, State=41326),
    dict(pet="belang", Type=2, Age=60, Breed1=266, Breed2=0, Gender=1, Color1=6, Color2=0, Color3=0, MaturitySize=2, FurLength=1, Health=1, Quantity=1, State=41326),
    dict(pet="bobo",   Type=1, Age=36, Breed1=307, Breed2=0, Gender=1, Color1=2, Color2=0, Color3=0, MaturitySize=2, FurLength=1, Health=1, Quantity=1, State=41326),
    dict(pet="kiki",   Type=1, Age=12, Breed1=307, Breed2=0, Gender=2, Color1=1, Color2=0, Color3=0, MaturitySize=2, FurLength=1, Health=1, Quantity=1, State=41326),
    dict(pet="rambo",  Type=1, Age=84, Breed1=307, Breed2=0, Gender=1, Color1=5, Color2=0, Color3=0, MaturitySize=3, FurLength=1, Health=2, Quantity=1, State=41326),
    dict(pet="mochi",  Type=2, Age=36, Breed1=266, Breed2=0, Gender=2, Color1=5, Color2=0, Color3=0, MaturitySize=2, FurLength=1, Health=1, Quantity=1, State=41327),
    dict(pet="sushi",  Type=1, Age=48, Breed1=307, Breed2=0, Gender=2, Color1=2, Color2=0, Color3=0, MaturitySize=2, FurLength=1, Health=1, Quantity=1, State=41327),
])
DEMO["mixed_breed"] = ((DEMO.Breed2 > 0) & (DEMO.Breed2 != DEMO.Breed1) | (DEMO.Breed1 == 307)).astype(int)
Xd = DEMO[spec["cols"]].copy()
for c in CAT_COLS:
    if c in Xd:
        Xd[c] = pd.Categorical(Xd[c], categories=full[c].cat.categories)
DEMO["long_stay_risk"] = m.predict_proba(Xd)[:, 1]
mult = np.clip(DEMO.long_stay_risk / DEMO.long_stay_risk.mean(), 0.5, 2.0)
DEMO["multiplier"] = (mult / mult.mean()).round(3)
(OUT / "demo_pet_boost.json").write_text(json.dumps({
    "model": PAYOUT, "holdout_roc_auc": RESULTS["holdout"][PAYOUT]["ROC-AUC"],
    "rule": "clip(risk / average risk of featured pets, 0.5, 2.0), rescaled to average 1",
    "pets": {r.pet: {"long_stay_risk": round(float(r.long_stay_risk), 4), "multiplier": float(r.multiplier)} for r in DEMO.itertuples()}}, indent=1))
DEMO[["pet", "Type", "Age", "long_stay_risk", "multiplier"]].round(3)
""")

# ------------------------------------------------------------------------------------------------ PART B
md(r"""
# Part B1. The cat-or-dog check on real rescue photos

A *pet moment* (a photo of your cat or dog) pays a shelter RM0.50, but only if the phone's check says the photo shows a cat or dog. Here we run **the exact model file the live app ships** (`public/models/petcheck.onnx` on GitHub) on real PetFinder.my photos.

The check was trained on 4,000 photos sampled from this same competition data. We rebuild that sample from its seed and **leave every one of those photos out**, so all numbers below are on photos the model never saw.
""")

code(r"""
BASE = "https://raw.githubusercontent.com/chowkuanlaw/verifur-kindness/main/public/models/"
for f in ["petcheck.onnx", "petcheck.json"]:
    urllib.request.urlretrieve(BASE + f, OUT / f)
pcard = json.loads((OUT / "petcheck.json").read_text())
sess = ort.InferenceSession(str(OUT / "petcheck.onnx"), providers=["CPUExecutionProvider"])
print("Shipped model card: pets pass", pcard["validation"]["pet_photos_pass"], "| non-pets slip", pcard["validation"]["non_pet_wrongly_pass"])

# The check's notebook drew its sample with glob over /kaggle/input; one walk gives the same sorted list, faster.
all_imgs = sorted(os.path.join(d, f) for d, _, fs in os.walk("/kaggle/input") for f in fs
                  if f.rsplit(".", 1)[-1] in ("jpg", "jpeg", "png") and not d.rsplit("/", 1)[-1].startswith("."))
all_imgs = [f for f in all_imgs if "imagenette" not in f.lower() and "cifar" not in f.lower()]
used_in_training = set(random.Random(42).sample(all_imgs, min(4000, len(all_imgs))))
print(f"{len(all_imgs):,} photos in the competition data; {len(used_in_training):,} were the check's training sample and are left out")

def pet_scores(paths, bs=64):
    out = []
    for i in range(0, len(paths), 512):
        imgs = load_many(paths[i:i + 512], max_side=448)
        xs = np.stack([letterbox(im, pcard["input_size"]) for im in imgs])
        out += [sess.run(["pet"], {"image": xs[j:j + bs]})[0].ravel() for j in range(0, len(xs), bs)]
    return np.concatenate(out) if out else np.zeros(0)
""")

code(r"""
t0 = time.time()
r = random.Random(1)
covers = [str(ADOPT / "train_images" / f"{pid}-1.jpg") for pid in df.PetID]
covers = [c for c in covers if os.path.exists(c) and c not in used_in_training]
test_covers = sorted(c for c in glob.glob(str(ADOPT / "test_images" / "*-1.jpg")) if c not in used_in_training)
others = [c for c in glob.glob(str(ADOPT / "train_images" / "*.jpg")) if not c.endswith("-1.jpg") and c not in used_in_training]
paw = sorted(glob.glob(str(PAW / "train" / "*.jpg"))) if PAW else []
paw = [c for c in paw if c not in used_in_training]
if SMOKE:
    covers, test_covers = covers[:300], test_covers[:100]
sets = {"Adoption listings, first photo (train)": covers, "Adoption listings, first photo (test)": test_covers,
        "Adoption listings, later photos (sample)": r.sample(others, min(N_OTHER, len(others))),
        "Pawpularity photos (sample)": r.sample(paw, min(N_PAW, len(paw)))}
SCORES = {k: pet_scores(v) for k, v in sets.items()}
thr = pcard["threshold"]
pc_rows = {k: {"photos": len(v), "pass the check": float((SCORES[k] >= thr).mean())} for k, v in sets.items()}
pid_type = dict(zip(df.PetID, df.Type))
cov_type = np.array([pid_type.get(Path(c).stem.rsplit("-", 1)[0]) for c in covers])
s = SCORES["Adoption listings, first photo (train)"]
pc_rows["  of which dogs"] = {"photos": int((cov_type == 1).sum()), "pass the check": float((s[cov_type == 1] >= thr).mean())}
pc_rows["  of which cats"] = {"photos": int((cov_type == 2).sum()), "pass the check": float((s[cov_type == 2] >= thr).mean())}
petcheck_table = pd.DataFrame(pc_rows).T
RESULTS["petcheck"] = {k: {kk: float(vv) for kk, vv in v.items()} for k, v in pc_rows.items()}
print(f"Scored {sum(map(len, sets.values())):,} photos in {time.time() - t0:.0f}s")
petcheck_table
""")

md(r"""
**Which real photos fail?** The Pawpularity data marks each photo with yes/no flags (eyes visible, face, near, action, accessory, group, collage, human, occlusion, info text, blur). Comparing pass rates by flag shows *why* a real photo fails, and a sample of failing listing photos shows what they look like.
""")

code(r"""
if PAW and (PAW / "train.csv").exists():
    pm = pd.read_csv(PAW / "train.csv")
    pk = [Path(p).stem for p in sets["Pawpularity photos (sample)"]]
    sc = pd.Series(SCORES["Pawpularity photos (sample)"], index=pk)
    pm = pm[pm.Id.isin(sc.index)].assign(passes=lambda d: (sc[d.Id].values >= thr))
    flags = [c for c in pm.columns if c not in ("Id", "Pawpularity", "passes")]
    by_flag = pd.DataFrame({f: {"photos with flag": int(pm[f].sum()), "pass rate with flag": pm.loc[pm[f] == 1, "passes"].mean(),
                                "pass rate without": pm.loc[pm[f] == 0, "passes"].mean()} for f in flags}).T.sort_values("pass rate with flag")
    RESULTS["petcheck_by_flag"] = {k: {kk: float(vv) for kk, vv in v.items()} for k, v in by_flag.to_dict("index").items()}
    display(by_flag.round(3))
fails = [c for c, v in zip(covers, SCORES["Adoption listings, first photo (train)"]) if v < thr]
pick = random.Random(3).sample(fails, min(24, len(fails)))
fig, axes = plt.subplots(3, 8, figsize=(16, 6.5))
for ax in axes.ravel():
    ax.axis("off")
for ax, pth in zip(axes.ravel(), pick):
    ax.imshow(load(pth, 256)); ax.set_title(f"score {SCORES['Adoption listings, first photo (train)'][covers.index(pth)]:.2f}", fontsize=8)
plt.suptitle("Random listing first photos that fail the check (pass mark 0.50)"); plt.tight_layout()
plt.savefig(OUT / "petcheck_failures.png", dpi=100); plt.show()
""")

md(r"""
# Part B2. The duplicate-photo check on real photos

**What the app does today.** For each pet moment the phone computes a 64-bit *difference hash* (shrink to 9×8 grey, compare neighbours). The server marks a photo as a near-duplicate if it is **3 bits or fewer** from an earlier photo by another account. The fraud notebook's simulator assumed that a cheater's edited copy always lands within 3 bits. Real edits may not.

**The test.** We take real listing photos, split their rescuers into two halves, and make 12 kinds of edited copy that a cheater might post as "my cat today": re-saved JPEG, half size, a phone screenshot, 5/10/20% crops, brighter, a colour filter, a mirror image, a 5° turn, a sticker and a white frame. We compare four ways of matching:

| Method | What it is | Runs on the phone? |
|---|---|---|
| **dHash ≤ 3 bits** | the app today | yes |
| **dHash, tuned** | same hash, threshold chosen on half A | yes |
| **dHash + mirror** | also hash the mirrored photo | yes (one more hash) |
| **Image features** | cosine similarity of MobileNetV3-Small features (mirror-aware) | yes: it is the backbone the app already downloads |

**Honest-side cost.** A false match wrongly marks an honest photo as copied. We measure it against **different pets** (all pairs), and separately for **the same pet's other photos** and **different pets from the same rescuer** (same room, same lighting), which are the hardest honest cases. Thresholds are chosen on half A so that at most 0.5% of photos falsely match a photo posted by **another rescuer** (pairs from the same rescuer are reported separately, because rescuers often reuse one photo for littermates). All reported numbers are on half B, with the false-match rate also extrapolated to a library of 10,000 earlier photos.
""")

code(r"""
def dhash(img):
    # Same as src/photo.ts: resize the colour image to 9x8 with a smooth filter, then grey with Rec. 601 weights.
    a = np.asarray(img.resize((9, 8), Image.LANCZOS), dtype=np.float64)
    g = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    bits = (g[:, :8] > g[:, 1:]).ravel()
    return int("".join("1" if b else "0" for b in bits), 2)

def phash(img):
    a = np.asarray(img.convert("L").resize((32, 32), Image.LANCZOS), dtype=np.float64)
    d = dct(dct(a, axis=0, norm="ortho"), axis=1, norm="ortho")[:8, :8].ravel()
    bits = d > np.median(d[1:])
    return int("".join("1" if b else "0" for b in bits), 2)

_POP = np.array([bin(i).count("1") for i in range(256)], np.uint8)
def hamming(a, b):
    x = np.bitwise_xor(np.asarray(a, np.uint64), np.asarray(b, np.uint64))
    return _POP[x.view(np.uint8).reshape(*x.shape, 8)].sum(-1)

def crop(img, frac, rng):
    k = math.sqrt(1 - frac)
    w, h = img.size; cw, ch = int(w * k), int(h * k)
    x, y = int(rng.integers(0, w - cw + 1)), int(rng.integers(0, h - ch + 1))
    return img.crop((x, y, x + cw, y + ch))

def jpeg(img, q):
    b = io.BytesIO(); img.save(b, "JPEG", quality=q); b.seek(0); return Image.open(b).convert("RGB")

def screenshot(img):
    w, h = img.size; W = w; H = max(h, int(w * 19.5 / 9))
    c = Image.new("RGB", (W, H), (250, 250, 250)); c.paste(img, (0, (H - h) // 2))
    ImageDraw.Draw(c).rectangle([0, 0, W, int(H * 0.05)], fill=(30, 30, 30))
    return jpeg(c.resize((W // 2, H // 2), Image.BILINEAR), 80)

def warm_filter(img):
    a = np.asarray(ImageEnhance.Color(ImageEnhance.Contrast(img).enhance(1.25)).enhance(1.4), dtype=np.float32)
    a = a * np.array([1.08, 1.0, 0.88]) + 6
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))

def sticker(img, rng):
    c = img.copy(); w, h = c.size; r_ = int(min(w, h) * 0.16)
    x, y = int(rng.integers(r_, w - r_)), int(rng.integers(r_, h - r_))
    ImageDraw.Draw(c).ellipse([x - r_, y - r_, x + r_, y + r_], fill=tuple(int(v) for v in rng.integers(0, 255, 3)))
    return c

EDITS = {"re-saved JPEG (quality 50)": lambda im, r: jpeg(im, 50),
         "half size": lambda im, r: im.resize((im.width // 2, im.height // 2), Image.BILINEAR),
         "phone screenshot": lambda im, r: screenshot(im),
         "crop 5%": lambda im, r: crop(im, 0.05, r), "crop 10%": lambda im, r: crop(im, 0.10, r),
         "crop 20%": lambda im, r: crop(im, 0.20, r),
         "brighter (+25%)": lambda im, r: ImageEnhance.Brightness(im).enhance(1.25),
         "colour filter": lambda im, r: warm_filter(im),
         "mirror image": lambda im, r: ImageOps.mirror(im),
         "turned 5 degrees": lambda im, r: im.rotate(5, resample=Image.BILINEAR, expand=True, fillcolor=(0, 0, 0)),
         "sticker": lambda im, r: sticker(im, r),
         "white frame": lambda im, r: ImageOps.expand(im, border=int(0.05 * max(im.size)), fill=(255, 255, 255))}
""")

code(r"""
t0 = time.time()
rng_d = np.random.default_rng(5)
cand = df[df.PhotoAmt >= 2].sample(frac=1, random_state=5)
cand = cand[[os.path.exists(ADOPT / "train_images" / f"{pid}-1.jpg") and os.path.exists(ADOPT / "train_images" / f"{pid}-2.jpg")
             for pid in cand.PetID]].head(N_DUP)
resc = cand.RescuerID.unique().copy(); rng_d.shuffle(resc)
halfA = set(resc[: len(resc) // 2])
cand["half"] = np.where(cand.RescuerID.isin(halfA), "A", "B")
origs = load_many([ADOPT / "train_images" / f"{pid}-1.jpg" for pid in cand.PetID])
seconds = load_many([ADOPT / "train_images" / f"{pid}-2.jpg" for pid in cand.PetID])
copies = {e: [fn(im, np.random.default_rng(1000 + i)) for i, im in enumerate(origs)] for e, fn in EDITS.items()}

def all_reprs(imgs):
    return {"dh": np.array([dhash(im) for im in imgs], np.uint64),
            "dhm": np.array([dhash(ImageOps.mirror(im)) for im in imgs], np.uint64),
            "ph": np.array([phash(im) for im in imgs], np.uint64),
            "emb": embed_images(imgs), "embm": embed_images([ImageOps.mirror(im) for im in imgs])}
R_orig, R_second = all_reprs(origs), all_reprs(seconds)
R_copy = {e: all_reprs(v) for e, v in copies.items()}
print(f"{len(origs):,} originals x {len(EDITS)} edits hashed and embedded in {time.time() - t0:.0f}s")
""")

code(r"""
# Distance between a NEW photo (a) and an EARLIER photo (b), per method. Smaller = more alike.
def dist(method, Ra, ia, Rb, ib):
    if method == "dHash":
        return hamming(Ra["dh"][ia], Rb["dh"][ib]).astype(float)
    if method == "dHash + mirror":
        return np.minimum(hamming(Ra["dh"][ia], Rb["dh"][ib]), hamming(Ra["dhm"][ia], Rb["dh"][ib])).astype(float)
    if method == "pHash":
        return hamming(Ra["ph"][ia], Rb["ph"][ib]).astype(float)
    if method == "Image features":
        s1 = (Ra["emb"][ia] * Rb["emb"][ib]).sum(-1); s2 = (Ra["embm"][ia] * Rb["emb"][ib]).sum(-1)
        return 1 - np.maximum(s1, s2)

def pair_matrix(method, R, idx):
    if method == "Image features":
        E, Em = R["emb"][idx], R["embm"][idx]
        return 1 - np.maximum(E @ E.T, Em @ E.T)
    a, b = np.meshgrid(idx, idx, indexing="ij")
    return dist(method, R, a, R, b)

METHODS = ["dHash", "dHash + mirror", "pHash", "Image features"]
pet_of = cand.PetID.to_numpy(dtype=object); resc_of = cand.RescuerID.to_numpy(dtype=object); half_of = cand.half.to_numpy(dtype=object)
POOL = 10000

def honest_matrix(method, half):
    idx = np.where(half_of == half)[0]
    M = pair_matrix(method, R_orig, idx)
    other_rescuer = resc_of[idx][:, None] != resc_of[idx][None, :]
    same_res_other_pet = (~other_rescuer) & (pet_of[idx][:, None] != pet_of[idx][None, :])
    return M, other_rescuer, same_res_other_pet

def per_photo_false_match(M, mask, t):
    # Share of photos whose nearest photo from ANOTHER rescuer is within the threshold (one photo vs the library).
    D = np.where(mask, M, np.inf)
    return float((D.min(1) <= t).mean())

def choose_threshold(method, max_rate=0.005):
    # Largest threshold at which at most 0.5% of half-A photos falsely match a photo from another rescuer in half A.
    M, other, _ = honest_matrix(method, "A")
    grid = np.arange(0, 33) if method != "Image features" else np.round(np.arange(0.0, 0.40, 0.005), 3)
    ok = [t for t in grid if per_photo_false_match(M, other, t) <= max_rate]
    return ok[-1] if ok else grid[0]

THR = {("dHash", "today: 3 bits"): 3}
for mth in METHODS:
    THR[(mth, "tuned on half A")] = choose_threshold(mth)
print({f"{k[0]} ({k[1]})": v for k, v in THR.items()})
""")

code(r"""
B = np.where(half_of == "B")[0]
rows, per_edit = {}, {}
for (mth, how), t in THR.items():
    label = f"{mth}, {how} (threshold {t})"
    caught = {e: float((dist(mth, R_copy[e], B, R_orig, B) <= t).mean()) for e in EDITS}
    M, other, same_res = honest_matrix(mth, "B")
    q = float((M[other] <= t).mean())                 # per pair, photos from different rescuers
    same_pet = float((dist(mth, R_second, B, R_orig, B) <= t).mean())
    rows[label] = {"edited copies caught (all 12 edits)": np.mean(list(caught.values())),
                   "worst edit caught": min(caught.values()),
                   f"honest photo falsely matched, library of {len(B):,}": per_photo_false_match(M, other, t),
                   "honest photo falsely matched, library of 10,000 (extrapolated)": 1 - (1 - q) ** POOL,
                   "pair matched: different pets, same rescuer": float((M[same_res] <= t).mean()) if same_res.any() else np.nan,
                   "pair matched: same pet, its next photo": same_pet}
    per_edit[label] = caught
dup_table = pd.DataFrame(rows).T
edit_table = pd.DataFrame(per_edit)
RESULTS["dup"] = {k: {kk: float(vv) for kk, vv in v.items()} for k, v in rows.items()}
RESULTS["dup_by_edit"] = {k: {kk: float(vv) for kk, vv in v.items()} for k, v in per_edit.items()}
RESULTS["dup_thresholds"] = {f"{k[0]} | {k[1]}": float(v) for k, v in THR.items()}
display(dup_table.round(4))
edit_table.round(3)
""")

md(r"""
**What a recycled photo really looks like to the hash.** The simulator in the main notebook assumed every recycled copy is 0–3 bits from its source. Here is the real distribution of dHash distances for each edit (half B). The main notebook's harder simulator draws recycled copies from these real distances instead of the 0–3 assumption, and this file is saved for it.
""")

code(r"""
dh_dist = {e: hamming(R_copy[e]["dh"][B], R_orig["dh"][B]).astype(int) for e in EDITS}
summary = pd.DataFrame({e: {"median bits": np.median(v), "within 3 bits": (v <= 3).mean(), "within 8 bits": (v <= 8).mean(),
                            "90th percentile bits": np.percentile(v, 90)} for e, v in dh_dist.items()}).T
_M, _other, _ = honest_matrix("dHash", "B")
neg_B = _M[np.triu(_other, 1)]
(OUT / "dhash_edit_distances.json").write_text(json.dumps({
    "edits": {e: np.bincount(v, minlength=65).tolist() for e, v in dh_dist.items()},
    "different_pets": np.bincount(neg_B.astype(int), minlength=65).tolist(),
    "note": "Counts of dHash bit distances (index = bits) on real PetFinder photos, half B. Used by the fraud simulator's recycled-photo attack."}))
fig, ax = plt.subplots(figsize=(11, 4))
ax.hist([dh_dist[e] for e in ["crop 5%", "crop 10%", "mirror image", "colour filter", "phone screenshot"]], bins=np.arange(0, 41),
        label=["crop 5%", "crop 10%", "mirror image", "colour filter", "phone screenshot"], histtype="step", lw=1.5, density=True)
ax.hist(neg_B, bins=np.arange(0, 41), color="grey", alpha=0.3, density=True, label="two different pets")
ax.axvline(3.5, color="k", ls=":"); ax.text(4, ax.get_ylim()[1] * 0.9, "app today: 3 bits", fontsize=9)
ax.set_xlabel("dHash bits between the copy and the original"); ax.set_ylabel("share of photos"); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(OUT / "dhash_distances.png", dpi=110); plt.show()
RESULTS["dhash_within3_by_edit"] = summary["within 3 bits"].to_dict()
summary.round(3)
""")

md(r"""
# Summary

The cell below prints the headline numbers from this run. Every figure is measured on rescuers the models never trained on.
""")

code(r"""
h = RESULTS["holdout"]; mo = RESULTS["money"]; d = RESULTS["dup"]
today = [k for k in d if "today" in k][0]
best_dup = max((k for k in d if "tuned" in k), key=lambda k: d[k]["edited copies caught (all 12 edits)"])
lines = [
    f"Long-stay model (locked holdout, {RESULTS['holdout_n_pets']:,} pets from {RESULTS['holdout_n_rescuers']:,} unseen rescuers, {RESULTS['holdout_base_rate']:.1%} waited 100+ days):",
    f"  species + age only: ROC-AUC {h['Logistic: species + age']['ROC-AUC']:.3f}; animal facts (payout model): {h[PAYOUT]['ROC-AUC']:.3f} ({h[PAYOUT]['95% interval']}); "
    f"all fields + photo: {h[BEST]['ROC-AUC']:.3f} ({h[BEST]['95% interval']})",
    f"  a random split would overstate ROC-AUC by {RESULTS['leak_gap_auc']:.3f}",
    f"  gaming: one-minute listing edits raise the all-fields payout weight by {RESULTS['gaming']['Trees: all listing fields']['average payout weight gain from gaming']:.1%} on average; animal-facts weight by {RESULTS['gaming'][PAYOUT]['average payout weight gain from gaming']:.1%}",
    f"Money to pets that really waited 100+ days, per RM1,000: flat RM{mo['Flat pricing, all pets featured']['RM per RM1,000 of sponsor money']:.0f}, "
    f"long-wait boost RM{mo['Long-wait boost, all pets featured']['RM per RM1,000 of sponsor money']:.0f} ({mo['Long-wait boost, all pets featured']['95% interval (RM)']}), "
    f"boost + riskiest third featured RM{mo['Boost + riskiest third featured']['RM per RM1,000 of sponsor money']:.0f} ({mo['Boost + riskiest third featured']['95% interval (RM)']})",
    f"Cat-or-dog check (shipped model) on unseen real photos: " + ", ".join(f"{k} {v['pass the check']:.1%}" for k, v in RESULTS["petcheck"].items() if not k.startswith("  ")),
    f"Duplicate check, edited copies caught: today {d[today]['edited copies caught (all 12 edits)']:.1%}; best ({best_dup}) {d[best_dup]['edited copies caught (all 12 edits)']:.1%}, "
    f"honest photos falsely matched: " + ", ".join(f"{k} {v:.2%}" for k, v in d[best_dup].items() if k.startswith("honest photo")),
]
print("\n".join(lines))
(OUT / "realdata_results.json").write_text(json.dumps(RESULTS, indent=1, default=float))
""")

nb = {"cells": C, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                               "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
(ROOT / "notebook" / "verifur_realdata.ipynb").write_text(json.dumps(nb, indent=1))
print("wrote notebook/verifur_realdata.ipynb with", len(C), "cells")
