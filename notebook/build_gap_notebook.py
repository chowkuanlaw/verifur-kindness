"""Builds notebook/verifur_what_each_part_adds.ipynb, the notebook behind three improvements:

  A. How much each part of the long-stay model adds (real PetFinder.my data), in ROC-AUC and in money.
  B. Care-update photos: can the app's own image features tell the same pet from a different one?
  C. How much each part of the fraud model adds (simulated world, real personas).
  D. How long the database must be awake, as built and with public pages served from the browser cache.

It reuses the real-data notebook's loading and split cells unchanged, and the public `verifur` package
(GitHub main) plus two new modules, ablation.py and dbtime.py.
Run:  python notebook/build_gap_notebook.py
"""
import json
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# ---- reuse the real-data notebook's cells (built in memory, not written)
_src = (ROOT / "notebook" / "build_realdata_notebook.py").read_text()
_ns = {"__file__": str(ROOT / "notebook" / "build_realdata_notebook.py")}
exec(compile(_src[:_src.index('nb = {"cells": C')], "build_realdata_notebook", "exec"), _ns)
RD = _ns["C"]


def rd(i, upto=None):
    s = RD[i]["source"]
    return s[:s.index(upto)] if upto else s


C = []


def _cell(kind, s):
    cell = {"cell_type": kind, "id": uuid.uuid5(uuid.NAMESPACE_URL, f"verifur-gap-{len(C)}").hex[:8],
            "metadata": {}, "source": s.strip("\n")}
    if kind == "code":
        cell.update(execution_count=None, outputs=[])
    C.append(cell)


md = lambda s: _cell("markdown", s)
code = lambda s: _cell("code", s)

md(r"""
# VeriFur: what each part adds, care-update photos, and database time

Part A and B use the competition's real PetFinder.my data with the same rescuer-grouped
locked holdout as the public real-data notebook. Part C and D use the public fraud simulator with real
Malaysia-Personas-1m participants. The same-pet level found in Part B is the one the live app uses for staged
payouts (`shared/carecheck.ts`).

**What it finds**
- **Fraud model, step by step (Part C):** rules alone let cheats take RM227 of every RM1,000; the full model lets
  them take RM0.27. Checking who opens the shared links is the biggest single part: without it, RM2.43. The
  extreme-signal layer barely moves that figure but doubles how many never-seen attack types are caught (40% to
  80%), at the cost of more honest money held for review (2.0% to 3.2%).
- **Long-stay model, step by step (Part A):** the facts a rescuer cannot change give ROC-AUC 0.733 on locked
  rescuers. Listing presentation adds a little more (0.769), but rescuers can change it, so the payout model leaves
  it out. Description text and photo features add nothing measurable.
- **Care-update photos (Part B):** at the level chosen on half of the rescuers, 36% of new photos of the same pet are
  released without a person, and 3.4% of another pet's photos from the same rescuer would be. So staged payouts
  release money on a photo match when it is clear and send the rest to a person.
- **Database time (Part D):** moving page reads into the browser saves little at the middle funnel (RM212 to RM207 a
  month), because every saved action wakes the database; at the cautious funnel it fits Neon's free plan (RM159 to
  RM114). Timestamps stay on the server, because the fraud model's timing signals depend on them.
""")
code(RD[1]["source"])            # imports, settings
code(RD[3]["source"])            # photo loading, MobileNetV3 features
code(RD[5]["source"])            # load train.csv
code(RD[7]["source"])            # feature groups
code(RD[9]["source"])            # first-photo features
code(RD[11]["source"])           # locked holdout by rescuer, folds, metrics
code(rd(12, "SPECS = {"))        # X_tab, add_photo, lgb_model, logit_model, _prep

# ------------------------------------------------------------------------------------------------ PART A
md(r"""
# Part A. What each part of the long-stay model adds

Each step adds one group of listing information to the boosted trees. Every step is scored three ways:
cross-validation by rescuer on the development rescuers (5 folds x 3 shuffles), one look at the locked
rescuers, and **money**: with a budget-neutral long-wait boost built from that step's predictions, how much of
every RM1,000 reaches pets that really waited 100+ days (flat pricing sends RM276).

The description text is new here: TF-IDF of words and word pairs, compressed to 24 numbers with an SVD fitted on
each training fold only.
""")
code(r"""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

STEPS = {
    "Species + age": dict(cols=["Type", "Age"]),
    "+ other animal facts (payout model)": dict(cols=ANIMAL),
    "+ care and fee": dict(cols=ANIMAL + CARE),
    "+ listing presentation (photo count, length, sentiment, photo labels)": dict(cols=ANIMAL + CARE + LISTING),
    "+ description text": dict(cols=ANIMAL + CARE + LISTING, text=True),
    "+ first-photo image features": dict(cols=ANIMAL + CARE + LISTING, text=True, photo=True),
}
GAMEABLE = {"Species + age": "no", "+ other animal facts (payout model)": "no", "+ care and fee": "partly",
            "+ listing presentation (photo count, length, sentiment, photo labels)": "yes",
            "+ description text": "yes", "+ first-photo image features": "yes"}

def add_text(Xtr, Xte, ttr, tte, k=24, seed=0):
    vec = TfidfVectorizer(min_df=3, max_features=30000, ngram_range=(1, 2), sublinear_tf=True, strip_accents="unicode")
    Ttr, Tte = vec.fit_transform(ttr), vec.transform(tte)
    svd = TruncatedSVD(k, random_state=seed).fit(Ttr)
    a, b = svd.transform(Ttr), svd.transform(Tte)
    Xtr, Xte = Xtr.copy(), Xte.copy()
    for j in range(k):
        Xtr[f"txt{j}"], Xte[f"txt{j}"] = a[:, j], b[:, j]
    return Xtr, Xte

def step_predict(st, dtr, dte, Etr, Ete, seed=0):
    Xtr, Xte = X_tab(dtr, st["cols"]), X_tab(dte, st["cols"])
    if st.get("text"):
        Xtr, Xte = add_text(Xtr, Xte, dtr.Description.fillna(""), dte.Description.fillna(""), seed=seed)
    if st.get("photo"):
        Xtr, Xte = add_photo(Xtr, Xte, Etr, Ete, seed=seed)
    m = lgb_model(seed).fit(Xtr, dtr.y.values, categorical_feature=[c for c in Xtr.columns if c in CAT_COLS])
    return m.predict_proba(Xte)[:, 1]

def step_calibrated(st, dtr, dte, Etr, Ete, seed=0):
    raw = step_predict(st, dtr, dte, Etr, Ete, seed)
    inner = np.zeros(len(dtr))
    for a, b in group_folds(dtr.RescuerID.values, 3, seed + 100):
        inner[b] = step_predict(st, dtr.iloc[a], dtr.iloc[b], Etr[a], Etr[b], seed)
    lg = lambda p: np.log(np.clip(p, 1e-5, 1 - 1e-5) / (1 - np.clip(p, 1e-5, 1 - 1e-5)))
    pl = LogisticRegression(C=100).fit(lg(inner).reshape(-1, 1), dtr.y.values)
    return pl.predict_proba(lg(raw).reshape(-1, 1))[:, 1]

def boost_weights(p, lo=0.5, hi=2.0):
    w = np.clip(p / p.mean(), lo, hi)
    return w / w.mean()

t0 = time.time()
CV, HOLDP = {}, {}
for name, st in STEPS.items():
    aucs = []
    for s in ((0,) if SMOKE else (0, 1, 2)):
        oof = np.zeros(len(dev))
        for a, b in group_folds(dev.RescuerID.values, 5, s):
            oof[b] = step_predict(st, dev.iloc[a], dev.iloc[b], EMB_dev[a], EMB_dev[b], s)
        aucs.append(roc_auc_score(dev.y, oof))
    CV[name] = (float(np.mean(aucs)), float(np.std(aucs)))
    HOLDP[name] = step_calibrated(st, dev, hold, EMB_dev, EMB_hold, seed=0)
    print(f"{name:70s} CV ROC-AUC {CV[name][0]:.4f}  holdout {roc_auc_score(hold.y, HOLDP[name]):.4f}  ({time.time() - t0:.0f}s)")
""")
code(r"""
yh = hold.y.values
r_codes = pd.factorize(hold.RescuerID)[0]
members = [np.where(r_codes == i)[0] for i in range(r_codes.max() + 1)]
brng = np.random.default_rng(11)
BOOT = [np.concatenate([members[i] for i in brng.integers(0, len(members), len(members))]) for _ in range(200 if SMOKE else 1000)]

def money(p, ix):
    w = boost_weights(p[ix])
    return 1000 * float((w * yh[ix]).sum() / w.sum())

names = list(STEPS)
rows = {}
flat = 1000 * yh.mean()
for i, name in enumerate(names):
    p = HOLDP[name]
    auc = roc_auc_score(yh, p)
    b_auc = np.array([roc_auc_score(yh[ix], p[ix]) for ix in BOOT])
    b_rm = np.array([money(p, ix) for ix in BOOT])
    row = {"CV ROC-AUC (by rescuer)": f"{CV[name][0]:.3f} ± {CV[name][1]:.3f}",
           "Locked holdout ROC-AUC": f"{auc:.3f} ({np.percentile(b_auc, 2.5):.3f}–{np.percentile(b_auc, 97.5):.3f})",
           "RM per RM1,000 to real long-stayers": f"{money(p, np.arange(len(yh))):.0f} ({np.percentile(b_rm, 2.5):.0f}–{np.percentile(b_rm, 97.5):.0f})",
           "Can a rescuer change it?": GAMEABLE[name]}
    if i:
        q = HOLDP[names[i - 1]]
        d_auc = np.array([roc_auc_score(yh[ix], p[ix]) - roc_auc_score(yh[ix], q[ix]) for ix in BOOT])
        d_rm = np.array([money(p, ix) - money(q, ix) for ix in BOOT])
        row["Gain in ROC-AUC vs step before"] = f"{auc - roc_auc_score(yh, q):+.3f} ({np.percentile(d_auc, 2.5):+.3f} to {np.percentile(d_auc, 97.5):+.3f})"
        row["Gain in RM vs step before"] = f"{money(p, np.arange(len(yh))) - money(q, np.arange(len(yh))):+.0f} ({np.percentile(d_rm, 2.5):+.0f} to {np.percentile(d_rm, 97.5):+.0f})"
    rows[name] = row
ablation_ls = pd.DataFrame(rows).T
RESULTS["longstay_ablation"] = ablation_ls.to_dict("index")
RESULTS["longstay_flat_rm"] = flat
print(f"Flat pricing sends RM{flat:.0f} per RM1,000 to real long-stayers on these rescuers.")
ablation_ls
""")

# ------------------------------------------------------------------------------------------------ PART B
md(r"""
# Part B. Care-update photos: same pet or a different one?

**The idea.** A sponsor's money for a pet is released to the shelter in stages. Each stage needs a new photo of
that pet (a care update). The app already computes, on the phone, the pet check and 1,024 image features of every
photo. A care update could be released automatically when it is

1. a cat or dog (the pet check),
2. **not a copy** of any earlier photo (photo-match distance above 0.21, the live level), and
3. **close enough to the pet's earlier photos** to be the same animal (distance at most a new level *t*).

Otherwise it goes to a person, never rejected by the model alone.

**The test.** PetFinder.my listings often hold several photos of the same pet. The listing's first photo is the
reference; its other photos (2 to 4) stand in for care updates. Wrong-pet photos come from three pools, from
easiest to hardest: any other pet of the same species, a pet of the same breed and main colour from another
rescuer, and **another pet from the same rescuer** (same room, same camera, same style). The level *t* is chosen
on half of the rescuers (A) and measured on the other half (B). Features are the app's: the shipped model's
image features, letterboxed to 224, int8, mirror-aware.

**Caveat.** A listing's photos are usually taken on the same day, so real care updates weeks apart (a different
pose, a haircut, a cone after surgery) will look less alike than this test's genuine pairs. The pass rate for
genuine updates here is an upper bound; the wrong-pet rates are the part to trust.
""")
code(r"""
import onnxruntime as ort
BASE = "https://raw.githubusercontent.com/chowkuanlaw/verifur-kindness/main/public/models/"
for f in ["petcheck.onnx", "petcheck.json"]:
    urllib.request.urlretrieve(BASE + f, OUT / f)
SESS = ort.InferenceSession(str(OUT / "petcheck.onnx"), providers=["CPUExecutionProvider"])
PC = json.loads((OUT / "petcheck.json").read_text())
COPY_LEVEL = 0.21

def lbox(img, size=224):
    s = size / max(img.size)
    im = img.resize((max(1, round(img.width * s)), max(1, round(img.height * s))), Image.LANCZOS, reducing_gap=3.0)
    c = Image.new("RGB", (size, size)); c.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
    return np.asarray(c, dtype=np.float32).transpose(2, 0, 1) / 255

def q8(e):
    e = e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12)
    return np.clip(np.round(e * 127), -127, 127).astype(np.int8)

def app_features(paths, bs=64):
    E, M = [], []
    for i in range(0, len(paths), bs):
        imgs = load_many(paths[i:i + bs], max_side=640)
        x = np.stack([lbox(im) for im in imgs] + [lbox(ImageOps.mirror(im)) for im in imgs])
        e = SESS.run(["embed"], {"image": x})[0]
        E.append(q8(e[:len(imgs)])); M.append(q8(e[len(imgs):]))
    return np.concatenate(E), np.concatenate(M)

def dist(Ea, Ma, Eb):
    # distance of new photo a (and its mirror) to earlier photo b, as the app computes it
    A, Am, B_ = Ea.astype(np.float32), Ma.astype(np.float32), Eb.astype(np.float32)
    nb = np.linalg.norm(B_, axis=1)
    c1 = np.einsum("ij,ij->i", A, B_) / (np.linalg.norm(A, axis=1) * nb)
    c2 = np.einsum("ij,ij->i", Am, B_) / (np.linalg.norm(Am, axis=1) * nb)
    return 1 - np.maximum(c1, c2)

t0 = time.time()
N_PETS = 400 if SMOKE else 5000
pool = df[df.PhotoAmt >= 2].sample(frac=1, random_state=21)
pool = pool[[(ADOPT / "train_images" / f"{p}-1.jpg").exists() and (ADOPT / "train_images" / f"{p}-2.jpg").exists() for p in pool.PetID]]
# favour rescuers with 2+ pets in the sample so the hardest pool exists
multi = pool.RescuerID.map(pool.RescuerID.value_counts()) >= 2
pets = pd.concat([pool[multi].head(int(N_PETS * 0.7)), pool[~multi].head(N_PETS - int(N_PETS * 0.7))]).reset_index(drop=True)
upd = [(i, k) for i, (pid, n) in enumerate(zip(pets.PetID, pets.PhotoAmt)) for k in range(2, int(min(n, 4)) + 1)
       if (ADOPT / "train_images" / f"{pid}-{k}.jpg").exists()]
ref_E, ref_M = app_features([ADOPT / "train_images" / f"{p}-1.jpg" for p in pets.PetID])
up_E, up_M = app_features([ADOPT / "train_images" / f"{pets.PetID[i]}-{k}.jpg" for i, k in upd])
up_pet = np.array([i for i, _ in upd])
print(f"{len(pets):,} pets from {pets.RescuerID.nunique():,} rescuers, {len(upd):,} update photos; features in {time.time() - t0:.0f}s")
""")
code(r"""
rng_b = np.random.default_rng(3)
resc = pets.RescuerID.unique().copy(); rng_b.shuffle(resc)
halfA = set(resc[: len(resc) // 2])
pet_half = np.where(pets.RescuerID.isin(halfA), "A", "B")
species, breed, colour, rescuer = pets.Type.to_numpy(), pets.Breed1.astype(int).to_numpy(), pets.Color1.astype(int).to_numpy(), pets.RescuerID.to_numpy()

def wrong_pet(i, pool):
    same_half = pet_half == pet_half[i]
    if pool == "same rescuer":
        c = np.where(same_half & (rescuer == rescuer[i]) & (np.arange(len(pets)) != i))[0]
    elif pool == "same breed and colour":
        c = np.where(same_half & (species == species[i]) & (breed == breed[i]) & (colour == colour[i]) & (rescuer != rescuer[i]))[0]
    else:
        c = np.where(same_half & (species == species[i]) & (rescuer != rescuer[i]))[0]
    return int(rng_b.choice(c)) if len(c) else -1

# genuine: update photo of pet i against pet i's reference; wrong: the same update photo against another pet's reference
D_gen = dist(up_E, up_M, ref_E[up_pet])
POOLS = ["same species", "same breed and colour", "same rescuer"]
D_wrong, W_ok = {}, {}
for pool_name in POOLS:
    other = np.array([wrong_pet(i, pool_name) for i in up_pet])
    ok = other >= 0
    d = np.full(len(up_pet), np.nan)
    d[ok] = dist(up_E[ok], up_M[ok], ref_E[other[ok]])
    D_wrong[pool_name], W_ok[pool_name] = d, ok
up_half = pet_half[up_pet]
is_copy = D_gen <= COPY_LEVEL
print(f"Update photos that the copy check would flag (distance <= {COPY_LEVEL}): {is_copy.mean():.1%} "
      "(a listing's second photo is sometimes a near-copy of its first; these go to review as copies)")

def rates(t, h):
    m = (up_half == h)
    out = {"genuine updates released automatically": float(((D_gen > COPY_LEVEL) & (D_gen <= t))[m].mean()),
           "genuine updates sent to a person": float((D_gen > t)[m & ~is_copy].sum() / max(1, (m & ~is_copy).sum()))}
    for p in POOLS:
        mm = m & W_ok[p]
        dd = D_wrong[p][mm]
        out[f"wrong pet released: {p}"] = float(((dd > COPY_LEVEL) & (dd <= t)).mean())
    return out

grid = np.round(np.arange(0.22, 0.61, 0.01), 2)
curveB = pd.DataFrame([{"level": t, **rates(t, "B")} for t in grid])
def choose(max_wrong):
    ok = [t for t in grid if rates(t, "A")["wrong pet released: same rescuer"] <= max_wrong]
    return float(ok[-1]) if ok else float(grid[0])
CHOICE = {f"same-rescuer wrong pets released at most {w:.0%} on half A": choose(w) for w in (0.02, 0.05, 0.10)}
care_tbl = pd.DataFrame({k: {"level": v, **rates(v, "B")} for k, v in CHOICE.items()}).T
RESULTS["care_update"] = {"n_pets": int(len(pets)), "n_updates": int(len(upd)), "copy_share": float(is_copy.mean()),
                          "choices": care_tbl.to_dict("index")}
for sp, code_ in (("dogs", 1), ("cats", 2)):
    t = CHOICE[list(CHOICE)[1]]
    m = (up_half == "B") & (species[up_pet] == code_)
    RESULTS["care_update"][f"{sp}: genuine released at 5% level"] = float(((D_gen > COPY_LEVEL) & (D_gen <= t))[m].mean())
    mm = m & W_ok["same rescuer"]
    RESULTS["care_update"][f"{sp}: same-rescuer wrong released at 5% level"] = float(((D_wrong["same rescuer"][mm] > COPY_LEVEL) & (D_wrong["same rescuer"][mm] <= t)).mean())
print({k: round(v, 3) for k, v in RESULTS["care_update"].items() if isinstance(v, float)})
care_tbl.round(3)
""")
code(r"""
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(curveB.level, curveB["genuine updates released automatically"], label="genuine update released (same pet)")
for p in POOLS:
    ax.plot(curveB.level, curveB[f"wrong pet released: {p}"], label=f"wrong pet released: {p}")
ax.axvline(CHOICE[list(CHOICE)[1]], ls="--", c="grey")
ax.set_xlabel("level t (distance to the pet's reference photo)"); ax.set_ylabel("share, half B"); ax.legend(fontsize=8)
ax.set_title("Care updates on real PetFinder.my photos")
plt.show()
""")

# ------------------------------------------------------------------------------------------------ PART C
md(r"""
# Part C. What each part of the fraud model adds

The public fraud simulator (GitHub main) with real Malaysia-Personas-1m participants. Each row is the same
train-only pipeline as the deployed system, averaged over six locked splits (the notebook's own split plus five
others), because one split holds only one ring, farm and bot operator.
""")
code("import os\nos.makedirs('verifur', exist_ok=True)\nopen('verifur/__init__.py', 'w').close()")
for name in ["simulator.py", "features.py", "model.py", "evaluate.py", "policy.py", "ablation.py", "dbtime.py"]:
    code(f"%%writefile verifur/{name}\n" + (ROOT / "verifur" / name).read_text())
code(r"""
import importlib, sys
sys.path.insert(0, os.getcwd())
from verifur.simulator import load_personas, stand_in_personas, simulate, SimConfig, HF_PARQUET
from verifur.features import apply_rules, account_day_features, FEATURES
from verifur.ablation import stepwise_systems, leave_one_out_systems, run_ablation, split_seeds, FEATURE_GROUPS, KEYS
from verifur.dbtime import awake_hours_per_day, neon_month_usd

def get_personas(n):
    local = glob.glob("/kaggle/input/**/*alaysia*ersona*/**/*.parquet", recursive=True)
    if not local:
        try:
            urllib.request.urlretrieve(HF_PARQUET, "malaysia_personas.parquet"); local = ["malaysia_personas.parquet"]
        except Exception as e:
            print(f"Download failed: {type(e).__name__}")
    for src in local + [HF_PARQUET]:
        try:
            p = load_personas(n, src, seed=42); print(f"Loaded {len(p):,} personas from {src}"); return p, src
        except Exception as e:
            print(f"Could not read {src[:80]}: {type(e).__name__}")
    print("WARNING: stand-in personas"); return stand_in_personas(n), "stand-in"

N_HONEST = 1200 if SMOKE else 3000
personas, persona_source = get_personas(N_HONEST + 600)
t0 = time.time()
sim = simulate(personas, SimConfig(n_honest=N_HONEST))
acts = apply_rules(sim)
acts["label"] = acts.account_id.map(sim["accounts"].set_index("account_id").label)
F = account_day_features(sim, acts)
RESULTS["persona_source"] = persona_source
print(f"{len(F):,} account-days, {F.is_fraud.mean():.1%} with cheating, built in {time.time() - t0:.0f}s")
""")
code(r"""
pd.set_option("display.width", 220)
t0 = time.time()
step_sum, step_per = run_ablation(F, stepwise_systems(), seeds=split_seeds(2 if SMOKE else 5))
print(f"stepwise in {time.time() - t0:.0f}s")
step_sum["Change in RM to cheats vs row above"] = step_sum[KEYS[0]].diff()
RESULTS["fraud_stepwise"] = step_sum.round(4).to_dict("index")
step_sum.round(3)
""")
code(r"""
t0 = time.time()
loo_sum, loo_per = run_ablation(F, leave_one_out_systems(), seeds=split_seeds(2 if SMOKE else 5))
print(f"leave-one-out in {time.time() - t0:.0f}s")
base = loo_sum.loc["Deployed (all parts)"]
for k in KEYS[:3]:
    loo_sum[f"change: {k}"] = loo_sum[k] - base[k]
RESULTS["fraud_leave_one_out"] = loo_sum.round(4).to_dict("index")
loo_sum.round(3)
""")

# ------------------------------------------------------------------------------------------------ PART D
md(r"""
# Part D. How long must the database be awake?

Neon bills each hour the database is awake and suspends it after 5 idle minutes; its Free plan includes 100
compute-unit hours a month (400 hours at the 0.25-unit size). The simulated honest participants' own timestamps
give the answer for each funnel of 1,000 sign-ups, for the app as built and with public pages served from the
browser and CDN cache, and with writes queued for a nightly batch (see `verifur/dbtime.py`; a queue such as a
free key-value store is an extra service, priced here at its free tier). Vercel Pro (US$20 a month) is kept in both, because the free
Hobby plan is for non-commercial use. Review time and transfer fees are carried over unchanged from the public
fraud notebook's money table.
""")
code(r"""
USD_TO_MYR = 4.1
VERCEL_PRO = 20.0
NON_HOSTING_RM = {"Cautious": 32.0, "Middle": 70.0, "Strong": 135.0}   # review + appeals + transfer fees, public notebook v7
RAISED_RM = {"Cautious": 686.0, "Middle": 1647.0, "Strong": 3294.0}   # public notebook v7
FUNNEL = {"Cautious": (0.25, 0.50), "Middle": (0.40, 0.75), "Strong": (0.60, 1.00)}
rows = {}
for fn, (s, a) in FUNNEL.items():
    for design in ["as built", "browser-first", "writes queued"]:
        hrs = np.mean([awake_hours_per_day(sim, s, a, design, SimConfig().days, seed=k)["database awake (hours/day)"] for k in range(3)])
        r = awake_hours_per_day(sim, s, a, design, SimConfig().days, seed=0)
        storage_gb = r["writes per month"] * 3 * 1e-6          # about 1 KB a row, actions + opens + day rows, three months kept
        neon_usd, plan = neon_month_usd(hrs, storage_gb)
        hosting = (VERCEL_PRO + neon_usd) * USD_TO_MYR
        total = hosting + NON_HOSTING_RM[fn]
        rows[(fn, design)] = {"database awake (hours/day)": hrs, "database reads per month": r["database reads per month"],
                              "Neon": plan, "hosting (RM/month)": hosting, "total running cost (RM/month)": total,
                              "share of money raised (%)": 100 * total / RAISED_RM[fn]}
db_tbl = pd.DataFrame(rows).T
RESULTS["db_time"] = {f"{k[0]} / {k[1]}": {kk: (vv if isinstance(vv, str) else float(vv)) for kk, vv in v.items()} for k, v in rows.items()}
db_tbl.round(1)
""")
code(r"""
(OUT / "gap_results.json").write_text(json.dumps(RESULTS, indent=1, default=float))
print("saved gap_results.json")
""")

nb = {"cells": C, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                               "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = Path(__file__).resolve().parent / "verifur_what_each_part_adds.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("wrote", out, "with", len(C), "cells")
