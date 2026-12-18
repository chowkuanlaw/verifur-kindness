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
| 8 | The **unseen-attack test**: each cheating strategy removed from training, then tested |
| 9 | Error analysis: which honest people get false alarms |
| 10 | Export of the model the live server uses, with a parity check |
| 11 | **Operating cost per 1,000 active users** against the money they route to shelters |

All data here is synthetic and labelled as such. Settings: CPU is enough; Internet **on** to load the personas from Hugging Face. Runtime about 10 minutes.
""")

md("## 0. The `verifur` package\nThe same code runs in the GitHub repo and here. These cells write it to disk so the notebook runs end to end.")
code("import os\nos.makedirs('verifur', exist_ok=True)\nopen('verifur/__init__.py', 'w').close()")
for name in ["simulator.py", "features.py", "model.py"]:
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
## 8. The unseen-attack test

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

md("## 9. Error analysis: who gets false alarms?")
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
## 10. Export for the live server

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
## 11. Operating cost per 1,000 active users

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
## 12. Summary and limits

- **Rules only:** RM203 of every RM1,000 paid goes to cheaters (ladder table, section 6).
- **Final system** (boosted trees + graph features + extreme signals): **RM0.16 per RM1,000**, stopping 99.94% of cheat money, with 3.2% of honest money delayed for review and 0.94% rejected.
- **Unseen attacks:** the model alone catches 0% to 80% depending on the strategy (self-clicks 80%, scripted bots 61%, slow cheaters 50%, click farms 46%, rings 0.3%, recycled photos 0%). With the extreme-signal layer, five of six strategies are caught 89% to 100% of the time. The exception is recycled photos (2.8%), where the photo rules already stop 76% of the money.
- **Error analysis:** false alarms fall on honest look-alikes (office teams, group-chat sharers, night-shift workers, VPN users) at two to four times the base rate; 5.3% of honest people see at least one rejected day, which they can appeal.
- **Cost:** see section 11; inference runs in the browser and in a nightly function, so hosting is mostly a fixed platform fee.

**Limits.** The cheating here is simulated from documented recipes, so scores on *seen* attacks are optimistic; the unseen-attack test and the real red-team test (next version) are the numbers to trust. Office teams are the honest group most like a ring. The closed-circle signal assumes a ring cannot get outsiders to open its links; a ring that pays outsiders to open, or that spreads over months, would weaken it, which is what the red team will test. The model relies heavily on action volume, so cheaters who stay at honest volumes are the main open risk. Photo checks (cat-or-dog model, duplicate hash) are validated in the separate [pet-check notebook](https://www.kaggle.com/code/chowkuanlaw/verifur-petcheck). Cost figures use list prices and the simulated activity level; real traffic will differ.
""")

nb["cells"] = C
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                  "language_info": {"name": "python"}}
out = ROOT / "notebook" / "verifur_fraud_model.ipynb"
nbf.write(nb, out)
print("wrote", out, len(C), "cells")
