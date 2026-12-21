"""Builds notebook/verifur_fraud_model.ipynb from the verifur package so the Kaggle notebook is self-contained.

Run:  python notebook/build_notebook.py
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# VeriFur Kindness: catching fake kindness so sponsor money reaches shelters

**PetFinder.my – AI Fur Good** hackathon entry. In [VeriFur Kindness](https://verifur-kindness.vercel.app), companies and brands fund a challenge; people complete short kindness actions for rescue pets (share a pet, post a pet moment, a myth-buster quiz, a shelter visit); and **only actions our models verify as genuine are paid**, straight to shelters.

This notebook builds and validates the fraud layer: the part that decides which actions are real.

| Step | What it shows |
|---|---|
| 1–3 | Honest participants built from **Malaysia-Personas-1m**, plus **six documented cheating strategies** and honest look-alikes |
| 4 | **Rules-only baseline**: how much sponsor money cheaters take with simple checks |
| 5–6 | Account-day features, then a model ladder with **cross-validation grouped by cheating group** |
| 7 | An **extreme-signal layer** learned from honest behaviour only |
| 8 | **Baselines on a locked holdout**: rules, a one-feature velocity rule and logistic regression against the final system, on the same unseen people, with thresholds set on training data only and 95% intervals; a later-week test; a leakage audit; a check that the choice of split does not drive the result |
| 9 | The **unseen-attack test**: each cheating strategy removed from training, then tested |
| 10 | **Error analysis**: who gets false alarms, real examples of false alarms and missed cheats, and what each kind of mistake costs in RM |
| 11 | Export of the model the live server uses, with a parity check |
| 12 | **Operating cost per 1,000 active users** |
| 13 | **Money raised per 1,000 sign-ups against running cost**, with every assumption stated |
| 14 | Summary and limits |
| 15 | **v6: new-account probation**: holding part of a new account's first three days of money until day 4, on the same locked holdout |
| 16 | **v6: the "mimic"**, a cheater who copies honest volumes, tested seen and never seen, with four features that do not count actions |
| 17 | **v6: the most a quiet cheater can take** under the RM3 daily cap |
| 18 | **v6: what to keep** |

All data here is synthetic and labelled as such. Settings: CPU is enough; Internet **on** to load the personas from Hugging Face. Runtime about 25 minutes.
""")

md("## 0. The `verifur` package\nThe same code runs in the GitHub repo and here. These cells write it to disk so the notebook runs end to end.")
code("import os\nos.makedirs('verifur', exist_ok=True)\nopen('verifur/__init__.py', 'w').close()")
for name in ["simulator.py", "features.py", "model.py", "evaluate.py", "policy.py"]:
    code(f"%%writefile verifur/{name}\n" + (ROOT / "verifur" / name).read_text())

code(r"""
import glob, json, time, warnings
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import Markdown, display
warnings.filterwarnings("ignore")
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
from verifur.simulator import *
from verifur.features import *
from verifur.model import *
from verifur.evaluate import *
from verifur.policy import *
SMOKE_TEST = os.environ.get("VERIFUR_SMOKE_TEST", "0") == "1"
N_HONEST = 1200 if SMOKE_TEST else 3000
""")

md(r"""
## 1. Honest participants from Malaysia-Personas-1m

Each honest participant is a synthetic Malaysian adult from [Malaysia-Personas-1m](https://huggingface.co/datasets/Chowkuan/Malaysia-Personas-1m) (MIT licence). Their age, state, employment, digital savviness and hobbies (cat or dog owners) shape when they are active, how often they act, and whether they post pet moments.
""")
code(r"""
def get_personas(n):
    local = glob.glob("/kaggle/input/**/*alaysia*ersona*/**/*.parquet", recursive=True)
    if not local:   # download the parquet once (about 320 MB) with the standard library
        try:
            import urllib.request
            urllib.request.urlretrieve(HF_PARQUET, "malaysia_personas.parquet")
            local = ["malaysia_personas.parquet"]
        except Exception as e:
            print(f"Download failed: {type(e).__name__}")
    for src in local + [HF_PARQUET]:
        try:
            p = load_personas(n, src, seed=42)
            print(f"Loaded {len(p):,} personas from {src}")
            return p, src
        except Exception as e:
            print(f"Could not read {src[:80]}: {type(e).__name__}")
    print("WARNING: using the offline stand-in personas (same columns). Turn Internet on for the real dataset.")
    return stand_in_personas(n), "stand-in"

personas, persona_source = get_personas(N_HONEST + 600)
personas.head(3)[["persona_id", "age", "state", "employment_status", "digital_savviness"]]
""")

md(r"""
## 2. The cheating strategies (attack recipes)

Six strategies, from crude to subtle. The honest side also contains **look-alikes** that make detection hard: office teams who open each other's links, night-shift workers, VPN users, fast readers and households sharing a phone.
""")
code(r"""
display(Markdown(attack_recipes_markdown()))
""")

md("## 3. Simulate four weeks of activity")
code(r"""
t0 = time.time()
sim = simulate(personas, SimConfig(n_honest=N_HONEST))
acc, act, opn = sim["accounts"], sim["actions"], sim["opens"]
print(f"{len(acc):,} accounts, {len(act):,} actions, {len(opn):,} link opens in {time.time() - t0:.0f}s")
summary = act.assign(label=act.account_id.map(acc.set_index("account_id").label)) \
             .pivot_table(index="label", columns="action_type", values="action_id", aggfunc="count", fill_value=0)
summary["accounts"] = acc.label.value_counts()
summary
""")

md(r"""
## 4. Baseline: simple rules only

The rules any app would start with: a share counts when at least two devices other than the sharer's open the link within 48 hours; a pet moment needs a cat or dog, a photo taken within 24 hours and no near-duplicate of an earlier photo; the quiz needs at least one second per question on average; a shelter visit needs a valid QR scan nearby. Plus one quiz and one pet moment per day, and a RM3 daily cap.
""")
code(r"""
acts = apply_rules(sim)
acts["label"] = acts.account_id.map(acc.set_index("account_id").label)
paid = acts.groupby("label").rule_pay_rm.sum()
print(f"Total paid under rules only: RM{paid.sum():,.0f}; to cheaters: RM{paid.drop('honest').sum():,.0f} "
      f"(RM{1000 * paid.drop('honest').sum() / paid.sum():.0f} per RM1,000)")
paid.sort_values(ascending=False).to_frame("RM paid under rules only").round(0)
""")

md(r"""
## 5. Account-day features

The server makes its decision for each account and day **48 hours after the day ends** (the hold period), using only what it knows by then. 34 features in four groups: timing (night activity, regularity), devices and networks (emulators, hosting networks, how many accounts share a device), link opens (speed, same-network opens, opener variety) and **graph** features (opens from other users' phones, mutual opening, mutual opening between people who never share a network).

Four of the graph features target **rings**, the hardest cheat in the v2 run (only 37% caught when unseen). A ring is a closed group of strangers who open each other's links every day. Honest look-alikes are colleagues on a shared office network and the odd friend who also plays. So we measure:
- **stranger partners**: how many people with no shared network you and they both open each other's links;
- **circle closure**: with 3 or more such partners, how many of them also open *each other's* links;
- **partner repeat days**: the most days any one partner has opened your links;
- **closed-circle partners**: the stranger-partner count, but only when at least 95% of your link opens come from other participants. Honest people mostly share with friends who don't use the app; a ring has no outsiders.
""")
code(r"""
t0 = time.time()
F = account_day_features(sim, acts)
print(f"{len(F):,} account-days, {F.is_fraud.mean():.1%} with cheating, built in {time.time() - t0:.0f}s")
F.groupby("label")[["night_frac", "frac_net_datacenter", "frac_open_fast", "reciprocity_strangers",
                    "stranger_partners", "circle_closure", "closed_circle_partners", "photo_near_dup_rate"]].mean().round(2)
""")

md(r"""
## 6. Model ladder

Five folds, **grouped by cheating group**: a click farm, ring, bot operator or sock-puppet owner is never split between training and testing. Thresholds are set from honest behaviour: **hold for review** above the level of the riskiest 3% of honest account-days, **reject** above the riskiest 0.5%.
""")
code(r"""
fold = folds(F)
results = {"0. Rules only": money_outcome(F, np.zeros(len(F)), 1, 2)}
scores = {}
for name, (feats, mk) in LADDER.items():
    s = oof_scores(F, feats, mk, fold); scores[name] = s
    th, tr = thresholds(F, s)
    results[name] = {**ranking_metrics(F, s), **money_outcome(F, s, th, tr)}
pd.DataFrame(results).T.round(3)
""")

md(r"""
## 7. Extreme-signal layer

A supervised model learns the cheating it has seen. To catch new kinds, a second layer flags any account-day where **two or more signals are beyond what 99.5% of honest account-days show** (limits learned from honest rows only, no attack labels). Two extreme signals = hold for review; three = reject.

Many signals are shares or ratios that stop at 1.0 (reciprocity, missing photo info). When lots of honest days already sit at 1.0, the 99.5% level *is* 1.0 and "beyond it" is impossible, so the signal would silently never fire. For those we flag "at 1.0" instead, but only if at most 1% of honest days sit there; otherwise the signal is switched off. The table shows the rule each signal ended up with and how often it fires on honest days.
""")
code(r"""
best = "3. Boosted trees + graph features"
extreme = oof_extreme(F, fold)
th, tr = thresholds(F, scores[best])
hold, reject = decide(scores[best], extreme, th, tr)
results["4. Boosted trees + graph + extreme signals"] = {**ranking_metrics(F, scores[best]), **money_outcome_flags(F, hold, reject)}
limits_all = signal_limits(F[F.label == "honest"])
display(limits_table(limits_all, F[F.label == "honest"]))
pd.DataFrame(results).T.round(3)
""")

md(r"""
## 8. Baselines on a locked holdout

Sections 6 and 7 use cross-validation, and there the hold and reject lines are drawn on the same out-of-fold scores they are then judged on. That flatters every model a little. This section is the stricter test the headline numbers should be read against:

- **A locked test set.** A quarter of people and cheating groups are set aside before anything is trained. Nobody in it, and no member of any ring, farm or sock-puppet group in it, appears in training. The split is made strategy by strategy: a quarter of each strategy's groups, and at least one, go to the test set, so every kind of cheat has groups on both sides (there are only 2 click farms, 3 rings and 4 bot operators). Up to version 6 this notebook used a stratified group k-fold, which balances rows rather than groups; with the real personas it left both click farms and all four bot operators in training. The table below shows the groups on each side, and a check after the results compares the two splits and ten other random splits.
- **Lines drawn on training data only.** Each system's hold and reject lines (the riskiest 3% and 0.5% of honest *training* days) and the extreme-signal limits come from the training rows, using out-of-fold scores inside the training set. The test set is scored once.
- **The same split for every system**, from rules only to the final system, so the comparison is like for like.
- **95% intervals** from bootstrap resamples of whole people and cheating groups, because the days of one person or one ring are not independent.

The baselines are **rules only**; a **velocity rule**, which flags days with many actions per active day (the strongest single feature, turned into the rule a team would write by hand after a first look at the data); and **logistic regression** on the 26 base features and on all 34 features.
""")
code(r"""
test_mask = split_holdout(F)
print(f"Locked test set: {test_mask.sum():,} account-days from {F.loc[test_mask, 'account_id'].nunique():,} accounts "
      f"({F.loc[test_mask, 'is_fraud'].mean():.1%} cheating). Training: {(~test_mask).sum():,} account-days.")
display(pd.DataFrame({"groups in training": F[~test_mask].groupby("label").group.nunique(),
                      "groups in locked test set": F[test_mask].groupby("label").group.nunique()}).fillna(0).astype(int))
display(leakage_audit(F, fold, test_mask))
single_feature_auc(F)
""")
code(r"""
sfa = single_feature_auc(F, top=1)
display(Markdown(f"**Leakage audit.** No single feature separates cheats from honest days on its own: the strongest, "
                 f"`{sfa.index[0]}`, reaches ROC-AUC {sfa.iloc[0, 0]:.2f} alone. A feature near 1.0 would point to a leak or a giveaway "
                 "in the simulation. The velocity rule below uses actions per active day, the feature the trained model leans on most."))
""")
HOLDOUT_COLS = '["RM to cheats per RM1,000 paid", "Cheat money stopped (%)", "Cheating days caught (%)", "Honest money delayed for review (%)", "Honest money rejected (%)", "Honest people with a rejected day (%)", "PR-AUC"]'
code(r"""
HOLDOUT_COLS = """ + HOLDOUT_COLS + r"""
N_BOOT = 100 if SMOKE_TEST else 300
t0 = time.time()
holdout_table, holdout_dec, F_test = run_holdout(F, test_mask, n_boot=N_BOOT)
print(f"{len(SYSTEMS)} systems trained on the training people and scored once on the locked people in {time.time() - t0:.0f}s.")
print("Each cell: point estimate (95% interval).")
holdout_table[HOLDOUT_COLS]
""")
md(r"""
### A later-week test

Cheating changes over time, so a model that only works on the weeks it learned from is not much use. Here each system is trained on the training people's **first three weeks** and tested on the locked people's **fourth week**: different people *and* a later period. A day's features still use that account's own history up to the day, exactly as the live server does.
""")
code(r"""
week4 = (F.day >= 21).to_numpy()
LATER = ["Rules only", "Velocity rule (actions per active day)", "Logistic regression, all 34 features",
         "Final: boosted trees + graph + extreme signals"]
later_table, later_dec, _ = run_holdout(F, test_mask & week4, train_mask=~test_mask & ~week4,
                                        systems={k: SYSTEMS[k] for k in LATER}, n_boot=N_BOOT)
print(f"Trained on {(~test_mask & ~week4).sum():,} account-days (weeks 1-3); tested on {(test_mask & week4).sum():,} "
      f"(week 4, locked people).")
later_table[HOLDOUT_COLS]
""")
code(r"""
pt = {k: v[3] for k, v in holdout_dec.items()}
ci = {k: v[4] for k, v in holdout_dec.items()}
FIN, LR, VEL = "Final: boosted trees + graph + extreme signals", "Logistic regression, all 34 features", "Velocity rule (actions per active day)"
key = "RM to cheats per RM1,000 paid"
overlap = ci[FIN].loc[key, "high"] >= ci[LR].loc[key, "low"]
lp = later_dec[FIN][3]
display(Markdown(f'''
**Reading the holdout.** On people it never saw, with lines drawn on training data only, the final system lets
**RM{pt[FIN][key]:.2f} of every RM1,000** reach cheats (95% interval RM{ci[FIN].loc[key, "low"]:.2f}–{ci[FIN].loc[key, "high"]:.2f}).
Rules only let RM{pt["Rules only"][key]:.0f} through, the velocity rule RM{pt[VEL][key]:.1f} and logistic regression on all
34 features RM{pt[LR][key]:.2f}. {"The intervals of the final system and logistic regression overlap, so on this test set the data cannot clearly separate them on leaked money; the final system's case rests on the unseen-attack test in section 9." if overlap else "The final system's interval sits clearly below logistic regression's, so the gain is not noise."}
The price is paid by honest people: the final system delays {pt[FIN]["Honest money delayed for review (%)"]:.1f}% and rejects
{pt[FIN]["Honest money rejected (%)"]:.2f}% of honest money on the locked set (logistic regression: {pt[LR]["Honest money delayed for review (%)"]:.1f}% and
{pt[LR]["Honest money rejected (%)"]:.2f}%; the velocity rule rejects {pt[VEL]["Honest money rejected (%)"]:.1f}%, because actions per active day takes only a few
values, so its hold and reject lines land on the same value and every flagged day is rejected outright).
In the later-week test the final system lets RM{lp[key]:.2f} per RM1,000 through and rejects {lp["Honest money rejected (%)"]:.2f}% of honest money,
so the result holds a week ahead. These holdout figures, not the cross-validated ones in sections 6 and 7, are the ones to quote.
'''))
""")

md(r"""
### Does the split drive the result?

A single locked split is one draw, and with only a few groups of some cheats it can tilt the figures. Here the four main systems are trained and tested again, without intervals, on the split used up to version 6 (which left the click farms and bot operators out of the test set) and on ten more strategy-by-strategy splits with other random seeds. If the final system's figures stay small and its lead over the baselines holds across splits, the headline does not hang on one lucky draw.
""")
code(r"""
SPLIT_SYSTEMS = ["Rules only", VEL, LR, FIN]
SPLIT_COLS = [key, "Cheat money stopped (%)", "Honest money delayed for review (%)", "Honest money rejected (%)"]
N_SPLITS = 3 if SMOKE_TEST else 10

def split_run(mask):
    Ftr_, Fte_ = F[~mask].reset_index(drop=True), F[mask].reset_index(drop=True)
    out = {}
    for name in SPLIT_SYSTEMS:
        s_, h_, r_ = fit_and_decide(Ftr_, Fte_, SYSTEMS[name])
        out[name] = holdout_metrics(Fte_, s_, h_, r_)
    return out

def missing_strategies(mask):
    cheats = sorted(set(F.label) - {"honest"})
    return [c for c in cheats if not mask[(F.label == c).to_numpy()].any()]

t0 = time.time()
old_mask = split_holdout_v6(F)
split_res = {"Split used up to v6": split_run(old_mask)}
split_missing = {"Split used up to v6": missing_strategies(old_mask), "This notebook's split": missing_strategies(test_mask)}
for i in range(N_SPLITS):
    m_ = split_holdout(F, seed=SEED + 101 + i)
    split_res[f"seed {i + 1}"] = split_run(m_)
    split_missing[f"seed {i + 1}"] = missing_strategies(m_)
others_missing = sorted({c for i in range(N_SPLITS) for c in split_missing[f"seed {i + 1}"]})
print(f"{1 + N_SPLITS} extra splits in {time.time() - t0:.0f}s.")
print("Cheating strategies missing from the test set: "
      + "; ".join(f"{k}: {', '.join(v) if v else 'none'}" for k, v in split_missing.items() if not k.startswith("seed"))
      + f"; the {N_SPLITS} other splits: {', '.join(others_missing) if others_missing else 'none'}")
rows = {}
for name in SPLIT_SYSTEMS:
    seeds = pd.DataFrame([split_res[f"seed {i + 1}"][name] for i in range(N_SPLITS)])
    for col in SPLIT_COLS:
        rows[(name, col)] = {"This notebook's split": pt[name][col],
                             "Split used up to v6": split_res["Split used up to v6"][name][col],
                             f"{N_SPLITS} other splits: median": seeds[col].median(),
                             "lowest": seeds[col].min(), "highest": seeds[col].max()}
split_table = pd.DataFrame(rows).T
split_table.round(2)
""")
code(r"""
fin_seeds = pd.DataFrame([split_res[f"seed {i + 1}"][FIN] for i in range(N_SPLITS)])
lr_seeds = pd.DataFrame([split_res[f"seed {i + 1}"][LR] for i in range(N_SPLITS)])
rules_seeds = pd.DataFrame([split_res[f"seed {i + 1}"]["Rules only"] for i in range(N_SPLITS)])
v6s = split_res["Split used up to v6"]
fin_beats_lr = int((fin_seeds[key] <= lr_seeds[key]).sum())
display(Markdown(f'''
**Reading the split check.** On the split used up to version 6, with no click farms or bot operators in the test set, rules only let
RM{v6s["Rules only"][key]:.0f} per RM1,000 reach cheats and the final system RM{v6s[FIN][key]:.2f}. On this notebook's split, which has every strategy,
the figures are RM{pt["Rules only"][key]:.0f} and RM{pt[FIN][key]:.2f}. Across {N_SPLITS} other strategy-by-strategy splits, rules only let
RM{rules_seeds[key].median():.0f} through (RM{rules_seeds[key].min():.0f}–{rules_seeds[key].max():.0f}) and the final system RM{fin_seeds[key].median():.2f}
(RM{fin_seeds[key].min():.2f}–{fin_seeds[key].max():.2f}), delaying {fin_seeds["Honest money delayed for review (%)"].median():.1f}% and rejecting
{fin_seeds["Honest money rejected (%)"].median():.2f}% of honest money (medians). The final system lets through no more than logistic regression on
all 34 features in {fin_beats_lr} of {N_SPLITS} splits. Rules-only figures swing most, because whether a bot operator or click farm lands in the test set
changes how much cheat money there is to pay.
'''))
""")

md(r"""
## 9. The unseen-attack test

The honest headline. For each cheating strategy, remove it **entirely** from training, then measure how much of it is still caught (at the 1% honest false-alarm level for the model, plus the extreme-signal layer).
""")
code(r"""
honest = (F.label == "honest").to_numpy()
rows = {}
for att in sorted(F.label.unique()):
    if att == "honest":
        continue
    m = (F.label == att).to_numpy()
    s = oof_scores(F, FEATURES, make_hgb, fold, exclude_label=att)
    t1 = np.quantile(s[honest], 0.99)
    tried = acts.loc[acts.label == att, "action_type"].map(ACTION_PRICE_RM).sum()
    rows[att] = {"Money already stopped by rules": 1 - acts.loc[acts.label == att, "rule_pay_rm"].sum() / tried,
                 "Seen in training: model": (scores[best][m] >= np.quantile(scores[best][honest], 0.99)).mean(),
                 "Never seen: model only": (s[m] >= t1).mean(),
                 "Never seen: model + extreme signals": ((s[m] >= t1) | (extreme[m] >= 2)).mean()}
unseen = pd.DataFrame(rows).T
print(f"Honest account-days flagged: model {(scores[best][honest] >= np.quantile(scores[best][honest], .99)).mean():.2%}, "
      f"with extreme signals {((scores[best] >= np.quantile(scores[best][honest], .99)) | (extreme >= 2))[honest].mean():.2%}")
unseen.round(3)
""")
code(r"""
ax = unseen.drop(columns="Money already stopped by rules").plot.barh(figsize=(9, 4), color=["#9aa5b1", "#e45756", "#4c78a8"])
ax.set_xlabel("share of cheating account-days caught"); ax.set_xlim(0, 1.02); ax.set_title("Catching cheats the model never saw")
plt.tight_layout(); plt.show()
""")

md("## 10. Error analysis: who gets false alarms?")
code(r"""
F["trait"] = F.account_id.map(acc.set_index("account_id").traits).fillna("").replace("", "none")
F["flag"] = hold | reject
h = F[F.label == "honest"].copy()
h["trait"] = h.trait.str.split(",")
h = h.explode("trait")
h.groupby("trait").agg(account_days=("flag", "size"), flagged_rate=("flag", "mean")).sort_values("flagged_rate", ascending=False).round(4)
""")
code(r"""
from sklearn.inspection import permutation_importance
m = make_hgb().fit(F.loc[fold != 0, FEATURES], F.loc[fold != 0, "is_fraud"])
pi = permutation_importance(m, F.loc[fold == 0, FEATURES], F.loc[fold == 0, "is_fraud"], scoring="average_precision",
                            n_repeats=3, random_state=42)
pd.Series(pi.importances_mean, FEATURES).sort_values(ascending=False).head(12).round(4).to_frame("PR-AUC drop when shuffled")
""")
md(r"""
### What the error analysis shows

**False alarms land on honest look-alikes.** Honest account-days with none of the look-alike traits are flagged (held or rejected) 2.95% of the time. Every look-alike group is flagged two to four times as often: PC or emulator users 12.8% (only 195 account-days, so a rough figure), office teams 7.7% (the largest group, 5,606 account-days), people sharing into busy group chats 7.1%, night-shift workers 7.0%, fast quiz readers 6.9%, VPN users 6.9% and shared family phones 5.9%. These are exactly the groups whose behaviour resembles a cheat: office teams open each other's links on one network, which is what a ring does.

**What a false alarm costs an honest person.** Most flags are holds, not rejections: 3.2% of honest money is delayed for review and 0.94% is rejected (section 7). Every held or rejected day shows plain-language reasons and can be appealed in the app. The number to drive down is that **5.3% of honest people have at least one rejected day** in four weeks, and office teams are its main source.

**Hardest cheats when never seen in training.** Recycled photos: the model alone catches none and the extreme-signal layer only 2.8%. In money terms this matters less than it looks, because the photo rules (duplicate hash, photo age, cat-or-dog check) already stop 76% of that strategy's money, and once the strategy is in training the model catches 98.7%. Rings come next: the model alone catches 0.3% of unseen ring days, but the extreme-signal layer, learned from honest behaviour only, lifts that to 89%. Slow cheaters reach 92% with the extreme signals, against 50% for the model alone.

**What the model leans on.** One feature dominates: actions per active day (shuffling it drops PR-AUC by 0.26), followed by the share of link opens from the sharer's own network (0.062) and opens from other VeriFur users' phones (0.029). That is a weakness: a cheater who keeps their volume at honest levels removes the strongest signal, which is why slow cheaters are the hardest to catch by the model alone. The graph features and the extreme-signal layer are the defence, and the red-team test in the next version targets exactly this.
""")

md(r"""
### Examples: false alarms and missed cheats

Rates hide what a mistake looks like. Below are the honest account-days the final system treated worst (rejections first, then the highest-scoring holds) and the cheating account-days that were paid the most. The reasons are the signals furthest beyond typical honest behaviour, in plain words, which is also what the app shows the person and the reviewer. Every row was scored by a cross-validated model that never trained on that person (sections 6 and 7).
""")
code(r"""
fp_ex, fn_ex = error_examples(F, scores[best], extreme, hold, reject)
display(Markdown("**False alarms: honest account-days held or rejected**")); display(fp_ex)
display(Markdown("**Missed cheats: cheating account-days that were paid**")); display(fn_ex)
miss = misses_by_attack(F, hold, reject)
miss
""")
code(r"""
top_trait = fp_ex.trait.iloc[0] if len(fp_ex) else "none"
worst = miss.index[0] if len(miss) else "none"
display(Markdown(f'''
**What the examples show.** The worst false alarms are look-alike days (the top one is a "{top_trait}" day): the reasons read like
a cheat's, which is why the app holds before it rejects and shows the reasons so the person can appeal. The misses are mostly days
where the cheater stayed at honest levels on the signals the model leans on most, so "why it looked honest" shows values close
to the honest median. **{worst}** accounts for {miss.loc[worst, "share of all leaked RM (%)"]:.0f}% of the cheat money that still gets through
(RM{miss.rm_leaked.sum():,.2f} in total over four weeks, out of RM{miss.rm_tried.sum():,.0f} that cheats got past the rules).
**{leak_by_account_age(F, hold, reject):.0%} of the cheat money still paid falls on an account's first three days**, before it has
built up a history to judge. A low cap on new accounts' first days (or holding their first payouts) is the cheapest fix for most of the leak.
'''))
""")
md(r"""
### What each kind of mistake costs

A false alarm and a missed cheat cost different things. A **missed cheat** pays sponsor money to a cheater instead of a shelter. A **false alarm** costs reviewer time if the day is held; if it is rejected, it costs an appeal, honest money that never reaches the shelter when the person does not appeal, and goodwill if they give up. The assumptions are listed in the first table and can be changed in `COST_ASSUMPTIONS`. Costs are in RM per RM1,000 of sponsor money the rules would pay out, on the same cross-validated decisions as above.
""")
code(r"""
display(pd.Series(COST_ASSUMPTIONS).to_frame("assumption (change to test)"))
def flags_from(score, ext=None):
    th_, tr_ = thresholds(F, score)
    return decide(score, np.zeros(len(F), int) if ext is None else ext, th_, tr_)
none_ = np.zeros(len(F), dtype=bool)
cv_flags = {"Rules only": (none_, none_),
            "Velocity rule": flags_from(F.actions_per_active_day.to_numpy(float)),
            "Logistic regression (base features)": flags_from(scores["1. Logistic regression"]),
            "Boosted trees + graph": flags_from(scores[best]),
            "Final system (+ extreme signals)": (hold, reject)}
cost_table = pd.DataFrame({k: mistake_costs(F, h_, r_) for k, (h_, r_) in cv_flags.items()}).T.round(2)
cost_table
""")
code(r"""
sweep = threshold_sweep(F, scores[best], extreme)
chosen = sweep[(sweep["hold line (honest days above it, %)"] == 3) & (sweep["reject line (%)"] == 0.5)]
rank = int(chosen.index[0]) + 1
display(sweep.head(8))
best_row = sweep.iloc[0]
fin_c, rules_c = cost_table.loc["Final system (+ extreme signals)"], cost_table.loc["Rules only"]
biggest = fin_c.drop("Total cost per RM1,000").idxmax()
display(Markdown(f'''
**Reading the costs.** With these assumptions, mistakes under rules only cost **RM{rules_c["Total cost per RM1,000"]:.0f} per RM1,000**,
almost all of it cheat money. The final system cuts that to **RM{fin_c["Total cost per RM1,000"]:.1f}**; its largest remaining cost is
"{biggest.lower()}" (RM{fin_c[biggest]:.1f}). So the model now costs more through honest people and reviewer time than through cheats,
which is the right way round, and it is where the next improvements should go (fewer false alarms on office teams).
On these *seen* attacks the extreme-signal layer adds cost (RM{fin_c["Total cost per RM1,000"]:.1f} against RM{cost_table.loc["Boosted trees + graph", "Total cost per RM1,000"]:.1f}
for the trees alone), because it holds more honest days; it earns its place on attacks the model has never seen (section 9),
which is the risk that matters once real cheaters adapt.
The lines used in the app (hold the riskiest 3% of honest days' score level, reject the riskiest 0.5%) rank **{rank} of {len(sweep)}** settings in the sweep;
the cheapest is hold {best_row.iloc[0]:g}% / reject {best_row.iloc[1]:g}% at RM{best_row.iloc[-1]:.1f} against RM{chosen.iloc[0, -1]:.1f}.
The sweep uses the same cross-validated scores it ranks, so any change of lines should be confirmed on the locked holdout of section 8 first.
'''))
""")

md(r"""
## 11. Export for the live server

The final model is trained on all data and exported as plain JSON (trees, thresholds and honest signal limits). The server function scores with the same algorithm; we check the export reproduces scikit-learn exactly.
""")
code(r"""
final = make_hgb().fit(F[FEATURES], F.is_fraud)
exported = export_hgb(final, FEATURES)
sample = F[FEATURES].sample(500, random_state=1)
diff = np.abs(score_exported(exported, sample) - final.predict_proba(sample)[:, 1]).max()
print(f"Parity check: max difference between exported scorer and scikit-learn = {diff:.2e}")
assert diff < 1e-6
limits = signal_limits(F[F.label == "honest"])
th, tr = thresholds(F, scores[best])
save_model({**exported, "signal_limits": limits}, "verifur_fraud_model.json", th, tr,
           {k: {kk: float(vv) for kk, vv in v.items()} for k, v in results.items()})
json.dump({"personas": persona_source, "smoke_test": SMOKE_TEST,
           "unseen_attack_test": unseen.round(4).to_dict(),
           "signal_rules": limits_table(limits, F[F.label == "honest"]).reset_index().to_dict("records")}, open("verifur_validation.json", "w"), indent=1)
print(f"verifur_fraud_model.json: {os.path.getsize('verifur_fraud_model.json') / 1e3:.0f} KB")
""")

md(r"""
## 12. Operating cost per 1,000 active users

The two models never call a paid API. The cat-or-dog check runs **in the browser** (ONNX Runtime Web, model trained in the [pet-check notebook](https://www.kaggle.com/code/chowkuanlaw/verifur-petcheck)), and the fraud model is a few hundred small trees scored in plain TypeScript inside one nightly settlement function. So the cost is ordinary hosting: a Vercel Pro team (Singapore region), a Neon Postgres database and a transactional email service for sign-in codes.

Traffic per user comes from the honest participants simulated above, scaled to 1,000 users and 30 days. Prices are the public list prices checked in December 2026 (USD). The assumptions are in the cell so anyone can change them.
""")
code(r"""
USD_TO_MYR = 4.1          # assumed exchange rate; change to today's rate
P = {  # list prices, USD
    "vercel_pro_month": 20.0,          # includes $20 usage credit + Flat Rate CDN tier: 1M requests, 1 TB transfer
    "vercel_cdn_req_per_m": 2.60,      # sin1, only beyond the included 1M
    "vercel_cpu_hr": 0.16, "vercel_mem_gb_hr": 0.0133,   # sin1 Fluid compute, paid from the $20 credit first
    "neon_cu_hr": 0.106, "neon_gb_month": 0.35,          # Neon Launch plan, no monthly minimum
    "email_free_per_month": 3000, "email_pro_month": 20.0}   # Resend: 3,000 free emails/month, then $20 for 50,000
A = {  # traffic and size assumptions
    "api_calls_per_active_day": 8,     # page load, status, feed and profile calls
    "api_calls_per_action": 2,         # submit + refresh
    "static_requests_per_active_day": 4,
    "cpu_s_per_call": 0.03, "mem_gb": 1.0, "wall_s_per_call": 0.2,   # conservative: no Fluid concurrency sharing
    "settle_cpu_s_per_1k_account_days": 2.0,
    "app_shell_mb": 0.17,              # index + JS + CSS, gzipped (Vite build)
    "petcheck_mb": 17.2,               # ONNX Runtime wasm (6.9 MB gzipped) + MobileNetV3 model (10.2 MB) + loader; cached 7 days
    "share_page_kb": 4,
    "db_kb_per_row": 1.0,              # row + indexes
    "db_awake_hours_per_day": 16, "db_cu": 0.25,   # scale-to-zero after 5 idle minutes; 0.25 CU minimum size
    "emails_per_user": 2,              # sign-in codes per month
}
H = acc.loc[acc.label == "honest", "account_id"]
k = 1000 / len(H) * 30 / SimConfig().days                   # scale to 1,000 users and 30 days
ha = act[act.account_id.isin(H)].copy(); ha["date"] = ha.ts.dt.date; ha["week"] = ha.ts.dt.isocalendar().week
active_days = ha[["account_id", "date"]].drop_duplicates().shape[0] * k
actions = len(ha) * k
opens = opn.share_id.isin(ha.action_id).sum() * k
pet_weeks = ha.loc[ha.action_type == "pet_moment", ["account_id", "week"]].drop_duplicates().shape[0] * k
account_days = len(F[F.label == "honest"]) * k
calls = active_days * A["api_calls_per_active_day"] + actions * A["api_calls_per_action"] + opens + 30
requests = calls + active_days * A["static_requests_per_active_day"]
gb = (active_days * A["app_shell_mb"] * 0.2 + pet_weeks * A["petcheck_mb"] + opens * A["share_page_kb"] / 1000) / 1000
cpu_h = (calls * A["cpu_s_per_call"] + account_days / 1000 * A["settle_cpu_s_per_1k_account_days"]) / 3600
mem_gb_h = calls * A["wall_s_per_call"] * A["mem_gb"] / 3600
db_gb = (actions + opens + account_days) * A["db_kb_per_row"] / 1e6
funcs = cpu_h * P["vercel_cpu_hr"] + mem_gb_h * P["vercel_mem_gb_hr"]
cdn_extra = max(0, requests - 1e6) / 1e6 * P["vercel_cdn_req_per_m"]
emails = 1000 * A["emails_per_user"]
cost = {"Vercel Pro (platform fee incl. $20 credit, 1M requests, 1 TB)": P["vercel_pro_month"],
        "Vercel usage beyond the $20 credit": max(0, funcs + cdn_extra - 20.0),
        "Neon Postgres compute": A["db_awake_hours_per_day"] * 30 * A["db_cu"] * P["neon_cu_hr"],
        "Neon storage (one month of new rows, cumulative)": db_gb * P["neon_gb_month"],
        "Sign-in email": 0.0 if emails <= P["email_free_per_month"] else P["email_pro_month"],
        "Model inference (browser + in-function trees)": 0.0}
usage = pd.Series({"active user-days": active_days, "kindness actions": actions, "share-link opens": opens,
                   "API calls": calls, "CDN requests": requests, "data transfer (GB)": gb,
                   "function CPU (hours)": cpu_h, "function memory (GB-hours)": mem_gb_h,
                   "function usage cost (USD, inside the $20 credit)": funcs, "new database data (GB)": db_gb}).round(2)
display(usage.to_frame("per 1,000 users per month"))
total_usd = sum(cost.values())
# funds: sponsor money the verified honest actions route to shelters (rules, then the final model's rejections removed;
# held money is assumed approved after review)
rej = results["4. Boosted trees + graph + extreme signals"]["Honest money rejected (%)"] / 100
funds_myr = acts.loc[acts.account_id.isin(H), "rule_pay_rm"].sum() * (1 - rej) * k
tbl = pd.Series(cost).round(2).to_frame("USD per month")
tbl.loc["Total"] = round(total_usd, 2)
tbl["RM per month"] = (tbl["USD per month"] * USD_TO_MYR).round(0)
display(tbl)
print(f"Money routed to shelters by 1,000 users at the simulated activity level: RM{funds_myr:,.0f} per month "
      f"(RM{funds_myr / 1000:.2f} per user)")
print(f"Hosting + inference: RM{total_usd * USD_TO_MYR:,.0f} per month = {100 * total_usd * USD_TO_MYR / funds_myr:.1f}% of those funds")
print(f"The included 1M CDN requests cover about {1e6 / requests * 1000:,.0f} users; the free email tier about "
      f"{P['email_free_per_month'] / A['emails_per_user']:,.0f} users (then $20/month for 50,000 emails)")
for frac in (1.0, 0.25, 0.10):
    print(f"  if users are {frac:.0%} as active as simulated: funds RM{funds_myr * frac:,.0f}, cost share "
          f"{100 * total_usd * USD_TO_MYR / (funds_myr * frac):.1f}%")
""")
md(r"""
**Reading the cost table.** Almost everything is fixed: the Vercel Pro platform fee and a small always-on share of a Neon database. Inference costs nothing on the server because the photo model runs on the phone and the fraud model is plain trees scored once a night. The heaviest item per user is the one-off pet-check download (about 17 MB, cached for a week), which is why the model is MobileNetV3-Small rather than a larger network. The printout above shows how many users the included CDN requests and the free email tier cover; beyond them, the next Vercel CDN tier is $20 a month for 10 million requests and sign-in email is $20 a month for 50,000 messages, so cost per user keeps falling as the user base grows. The live demo itself runs on the free Vercel Hobby and Neon Free plans; the Pro figures are for a real deployment, because Hobby is for non-commercial use.

**Who pays.** Sponsors (companies and brands) fund each challenge's budget, and verified actions move that money to shelters. A platform fee of a few percent on each sponsor budget would cover hosting several times over at the simulated activity level; payments themselves are simulated in this entry (ledger only, no payment rails).
""")

md(r"""
## 13. Money raised per 1,000 sign-ups against running cost

Section 12 prices hosting for 1,000 users who are all as active as the simulated participants. Real sign-ups are less active: many people join and act a few times, or never. So this section starts from **1,000 sign-ups** and three funnels, from cautious to strong. **These funnel numbers are assumptions, not measurements**; VeriFur has no real users yet, and the first pilot should replace them.

What is counted:
- **Money raised** is sponsor money that verified honest actions route to shelters, after the final system's rejections (held money is assumed approved after review). It needs sponsors with budget to match it; sponsor budget is assumed not to run out.
- **Cheat money stopped** is the money the rules alone would have paid to cheats, minus what the final system still pays, with cheating accounts at the simulated ratio to honest ones.
- **Running cost** is hosting (section 12, kept at its full-activity figure as an upper bound, since most of it is fixed), reviewer time for held days and appeals (section 10's assumptions) and bank-transfer fees for paying shelters.
""")
code(r"""
FUNNEL = {  # assumptions, not measurements: replace with pilot data
    "Cautious": {"share of sign-ups who act in a month": 0.25, "activity vs a simulated participant": 0.50},
    "Middle":   {"share of sign-ups who act in a month": 0.40, "activity vs a simulated participant": 0.75},
    "Strong":   {"share of sign-ups who act in a month": 0.60, "activity vs a simulated participant": 1.00},
}
PAYOUT = {"shelters paid per month": 10, "RM per bank transfer": 0.50}   # assumed: one monthly transfer per shelter
display(pd.DataFrame(FUNNEL).T)
print(f"Cheating accounts are kept at the simulated ratio: {100 * (acc.label != 'honest').sum() / len(H):.0f} per 100 honest accounts (an assumption too).")
per_pp = 30 / SimConfig().days / len(H)                        # per simulated honest participant, per 30 days
rule_pay_pp = F.day_rule_pay_rm.sum() * per_pp                 # money the rules pass, cheats included at the simulated ratio
c_fin = mistake_costs(F, hold, reject)
c_rules = mistake_costs(F, none_, none_)
funds_pp = funds_myr / 1000                                    # section 12: honest money to shelters after rejections
stopped_pp = (c_rules["Cheat money paid (missed cheats)"] - c_fin["Cheat money paid (missed cheats)"]) / 1000 * rule_pay_pp
leak_pp = c_fin["Cheat money paid (missed cheats)"] / 1000 * rule_pay_pp
labour_pp = (c_fin["Reviewer time for held days"] + c_fin["Reviewer time for appeals"]) / 1000 * rule_pay_pp
hosting_rm = total_usd * USD_TO_MYR
fees_rm = PAYOUT["shelters paid per month"] * PAYOUT["RM per bank transfer"]
rows = {}
for name, f in FUNNEL.items():
    eq = 1000 * f["share of sign-ups who act in a month"] * f["activity vs a simulated participant"]
    raised, labour = funds_pp * eq, labour_pp * eq
    cost_rm = hosting_rm + labour + fees_rm
    sponsor_spend = raised + leak_pp * eq
    rows[name] = {"people who act": 1000 * f["share of sign-ups who act in a month"],
                  "money raised for shelters (RM/month)": raised,
                  "cheat money stopped vs rules only (RM/month)": stopped_pp * eq,
                  "hosting (RM/month)": hosting_rm, "review + appeals (RM/month)": labour,
                  "transfer fees (RM/month)": fees_rm, "total running cost (RM/month)": cost_rm,
                  "running cost as % of money raised": 100 * cost_rm / raised,
                  "platform fee on sponsor budgets to break even (%)": 100 * cost_rm / sponsor_spend}
econ = pd.DataFrame(rows).T
econ.round(1)
""")
code(r"""
mid = econ.loc["Middle"]
display(Markdown(f'''
**Reading the money table.** In the middle funnel, 1,000 sign-ups route about **RM{mid["money raised for shelters (RM/month)"]:,.0f} a month** to shelters
and stop about **RM{mid["cheat money stopped vs rules only (RM/month)"]:,.0f}** of sponsor money that rules alone would have paid to cheats.
Running VeriFur for them costs about **RM{mid["total running cost (RM/month)"]:,.0f} a month** ({mid["running cost as % of money raised"]:.0f}% of the money raised),
so a platform fee of about {mid["platform fee on sponsor budgets to break even (%)"]:.0f}% on sponsor budgets would cover it. Hosting is mostly a fixed monthly fee,
so at a few thousand sign-ups the cost share falls quickly, while review time grows with activity. In the cautious funnel the fixed hosting fee weighs more
({econ.loc["Cautious", "running cost as % of money raised"]:.0f}% of money raised), which is why a first pilot should run on the free tiers, as the live demo does.
The fraud layer pays for itself on its own terms: the cheat money it stops is
{mid["cheat money stopped vs rules only (RM/month)"] / mid["total running cost (RM/month)"]:.1f} times the total running cost in the middle funnel.
'''))
""")

md("## 14. Summary and limits")
code(r"""
u = unseen["Never seen: model + extreme signals"]
hon = h.groupby("trait").flag.mean()
display(Markdown(f'''
- **Baselines, same locked holdout (section 8):** rules only let **RM{pt["Rules only"][key]:.0f}** of every RM1,000 reach cheats, a hand-written velocity rule
  RM{pt[VEL][key]:.1f}, logistic regression on all features RM{pt[LR][key]:.2f}, and the **final system RM{pt[FIN][key]:.2f}**
  (95% interval RM{ci[FIN].loc[key, "low"]:.2f}–{ci[FIN].loc[key, "high"]:.2f}), with lines drawn on training data only.
- **Honest cost on the holdout:** {pt[FIN]["Honest money delayed for review (%)"]:.1f}% of honest money delayed for review and {pt[FIN]["Honest money rejected (%)"]:.2f}% rejected;
  {pt[FIN]["Honest people with a rejected day (%)"]:.1f}% of honest people have at least one rejected day, which they can appeal.
- **A week ahead:** trained on weeks 1–3 and tested on other people's week 4, RM{later_dec[FIN][3][key]:.2f} per RM1,000 reaches cheats.
- **Unseen attacks (section 9):** with the extreme-signal layer, {(u >= 0.85).sum()} of {len(u)} strategies are caught at least 85% of the time even when never seen in training;
  the weakest is {u.idxmin().replace("_", " ")} ({u.min():.0%}), where the photo rules already stop {unseen.loc[u.idxmin(), "Money already stopped by rules"]:.0%} of its money.
- **Errors (section 10):** false alarms fall on honest look-alikes (office teams {hon.get("office_team", float("nan")):.1%} of days flagged, against {hon.get("none", float("nan")):.1%} for people with no look-alike trait).
  Mistakes cost RM{fin_c["Total cost per RM1,000"]:.1f} per RM1,000 under the final system against RM{rules_c["Total cost per RM1,000"]:.0f} with rules only.
- **Money (section 13):** in the middle funnel, 1,000 sign-ups raise about RM{mid["money raised for shelters (RM/month)"]:,.0f} a month for shelters, against a running cost of
  RM{mid["total running cost (RM/month)"]:,.0f} ({mid["running cost as % of money raised"]:.0f}%), and the fraud layer stops RM{mid["cheat money stopped vs rules only (RM/month)"]:,.0f} of cheat money.
'''))
""")
code(r"""
# every headline number in one file, so the writeup can be checked against the run
headline = {"personas": persona_source,
            "cv_ladder": {k: {kk: float(vv) for kk, vv in v.items()} for k, v in results.items()},
            "holdout": {k: {kk: float(vv) for kk, vv in v[3].items()} for k, v in holdout_dec.items()},
            "holdout_ci_rm_per_1000": {k: [float(v[4].loc[key, "low"]), float(v[4].loc[key, "high"])] for k, v in holdout_dec.items()},
            "week4": {k: {kk: float(vv) for kk, vv in v[3].items()} for k, v in later_dec.items()},
            "unseen": unseen.round(4).to_dict(), "flag_rate_by_trait": hon.round(4).to_dict(),
            "leak_on_first_3_days": leak_by_account_age(F, hold, reject), "misses_by_attack": miss.to_dict(),
            "mistake_costs": cost_table.to_dict(), "sweep_best": sweep.iloc[0].to_dict(), "sweep_rank_of_chosen": rank,
            "cost_usd_month": float(total_usd), "funds_myr_per_1000_active": float(funds_myr), "economics": econ.round(2).to_dict(),
            "counts": {"accounts": int(len(acc)), "honest": int(len(H)), "actions": int(len(act)), "opens": int(len(opn)),
                       "account_days": int(len(F)), "cheat_day_share": float(F.is_fraud.mean())}}
json.dump(headline, open("verifur_headline.json", "w"), indent=1, default=float)
print("wrote verifur_headline.json")
""")
md(r"""
**Limits.** The cheating here is simulated from documented recipes, so scores on *seen* attacks are optimistic; the locked holdout, the later-week test and the unseen-attack test are the numbers to trust, and a real red-team test is the next step. Office teams are the honest group most like a ring. The closed-circle signal assumes a ring cannot get outsiders to open its links; a ring that pays outsiders to open, or that spreads over months, would weaken it. The model leans on action volume; section 16 tests a cheater who stays at honest volumes. The cost of mistakes and the money per 1,000 sign-ups rest on stated assumptions (reviewer pay and time, appeal rates, how active real sign-ups are, the share of cheating accounts) that a pilot must replace with measurements. Photo checks (cat-or-dog model, duplicate hash) are validated in the separate [pet-check notebook](https://www.kaggle.com/code/chowkuanlaw/verifur-petcheck). Cost figures use list prices; real traffic will differ.
""")

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from v6_sections import add_v6_sections
add_v6_sections(md, code)

nb["cells"] = C
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                  "language_info": {"name": "python"}}
out = ROOT / "notebook" / "verifur_fraud_model.ipynb"
nbf.write(nb, out)
print("wrote", out, len(C), "cells")
