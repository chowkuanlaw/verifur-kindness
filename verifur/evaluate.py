"""Stricter validation for the VeriFur fraud layer: baselines, a locked holdout with confidence
intervals, a leakage audit, error analysis with examples, and the money cost of each kind of mistake.

Everything here reuses the decision logic in model.py, so the numbers describe what the live server does.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from .features import FEATURES, FEATURES_BASE
from .model import (SEED, SIGNALS_HIGH, SIGNALS_LOW, _CMP, count_extreme, decide, folds, make_hgb, make_logistic,
                    money_outcome_flags, signal_limits, thresholds)

# ------------------------------------------------------------------------------------------ baselines
# Every system is a "scorer": None means rules only (pay everything the rules pass);
# a string is a single feature used directly as the score (a hand-written rule);
# a tuple is (feature list, model factory, use the extreme-signal layer?).
SYSTEMS = {
    "Rules only": None,
    "Velocity rule (actions per active day)": "actions_per_active_day",
    "Logistic regression, base features": (FEATURES_BASE, make_logistic, False),
    "Logistic regression, all 34 features": (FEATURES, make_logistic, False),
    "Boosted trees + graph features": (FEATURES, make_hgb, False),
    "Final: boosted trees + graph + extreme signals": (FEATURES, make_hgb, True),
}

PLAIN = {   # plain words for the features that show up as reasons
    "actions_per_active_day": "many actions per active day",
    "night_frac": "acts mostly between midnight and 6 am",
    "frac_net_datacenter": "acts from hosting or VPN networks",
    "frac_dev_emulator": "acts from a phone emulator",
    "max_accts_per_device": "device shared by several accounts",
    "max_accts_per_net": "network shared by many accounts",
    "frac_open_fast": "share links opened within a minute",
    "frac_open_same_net": "share links opened on the sharer's own network",
    "frac_open_datacenter": "share links opened from hosting networks or emulators",
    "frac_open_desktop": "share links opened on desktops",
    "photo_near_dup_rate": "pet photos that copy someone else's",
    "photo_exif_missing_rate": "pet photos with no camera data",
    "frac_rule_failed": "many actions failed the basic rules",
    "frac_open_by_user_device": "share links opened by other VeriFur users' phones",
    "reciprocity": "opens each other's links with the same people",
    "reciprocity_strangers": "opens links back and forth with strangers",
    "out_opens_per_active_day": "opens many other users' links",
    "stranger_partners": "several stranger 'link partners'",
    "circle_closure": "link partners also open each other's links (closed circle)",
    "partner_repeat_days": "the same partner opens their links day after day",
    "closed_circle_partners": "all link opens come from inside the app",
    "opens_per_share": "many opens per share",
    "gap_cv_mean": "machine-regular timing between actions",
    "opener_diversity": "the same few devices open every link",
    "quiz_mean_log_ms": "answers quiz questions very fast",
    "quiz_cv": "unnaturally even quiz answer times",
    "mean_log_open_delay_s": "links opened very soon after sharing",
    "partner_cosession_frac": "acts within minutes of the accounts it swaps link opens with",
    "quiz_twin_rate": "gives the same quiz answers as a link partner on the same day",
    "top_opener_share": "two devices make most of the opens of its links",
    "gap_cv_all": "machine-regular gaps between actions",
}


def split_holdout(F: pd.DataFrame, test_frac=0.25, seed=SEED + 1) -> np.ndarray:
    """Lock away a quarter of people and cheating groups. Nothing about them is used until the final test.

    The split is made strategy by strategy: each label's groups (honest people, rings, farms, bot operators,
    sock-puppet groups) are shuffled and a quarter of them, at least one, go to the locked set, keeping at
    least one in training. So every strategy is on both sides, even those with only a few groups
    (2 click farms, 3 rings, 4 bot operators). A stratified group k-fold balances rows, not groups,
    and with real personas it left every click farm and bot operator in training.
    """
    rng = np.random.default_rng(seed)
    test_groups = []
    for label in sorted(F.label.unique()):
        groups = np.sort(F.loc[F.label == label, "group"].unique())
        if len(groups) < 2:
            continue
        n_test = min(max(1, int(np.floor(test_frac * len(groups) + 0.5))), len(groups) - 1)
        test_groups.extend(rng.permutation(groups)[:n_test])
    return F.group.isin(test_groups).to_numpy()


def split_holdout_v6(F: pd.DataFrame, test_frac=0.25, seed=SEED + 1) -> np.ndarray:
    """The v5/v6 split (stratified group k-fold on the label), kept only to compare against."""
    cv = StratifiedGroupKFold(n_splits=round(1 / test_frac), shuffle=True, random_state=seed)
    _, te = next(cv.split(F, F.label, F.group))
    test = np.zeros(len(F), dtype=bool)
    test[te] = True
    return test


def fit_and_decide(Ftr: pd.DataFrame, Fte: pd.DataFrame, system):
    """Train on Ftr only (scores, thresholds and honest signal limits), then decide on Fte.

    Thresholds come from out-of-fold scores *inside* the training set, so the test set never
    influences where the lines are drawn. Returns (score, hold, reject) for Fte.
    """
    n = len(Fte)
    if system is None:
        return np.zeros(n), np.zeros(n, bool), np.zeros(n, bool)
    honest_tr = (Ftr.label == "honest").to_numpy()
    if isinstance(system, str):
        s_tr, s_te = Ftr[system].to_numpy(float), Fte[system].to_numpy(float)
        th, tr = thresholds(Ftr, s_tr)
        return s_te, s_te >= th, s_te >= tr
    feats, mk, use_extreme = system
    inner = folds(Ftr)
    s_tr = np.zeros(len(Ftr))
    for k in np.unique(inner):
        m = mk().fit(Ftr.loc[inner != k, feats], Ftr.loc[inner != k, "is_fraud"])
        s_tr[inner == k] = m.predict_proba(Ftr.loc[inner == k, feats])[:, 1]
    th, tr = thresholds(Ftr, s_tr)
    s_te = mk().fit(Ftr[feats], Ftr.is_fraud).predict_proba(Fte[feats])[:, 1]
    ext = count_extreme(Fte, signal_limits(Ftr[honest_tr], v6=(use_extreme == "v6"))) if use_extreme else np.zeros(n, int)
    hold, reject = decide(s_te, ext, th, tr)
    return s_te, hold, reject


def holdout_metrics(F, score, hold, reject) -> dict:
    y = F.is_fraud.to_numpy()
    out = money_outcome_flags(F, hold, reject)
    out["Cheating days caught (%)"] = 100 * (hold | reject)[y == 1].mean()
    out["Honest days flagged (%)"] = 100 * (hold | reject)[y == 0].mean()
    if np.ptp(score) > 0:
        out["PR-AUC"] = average_precision_score(y, score)
    return out


def group_bootstrap(F, score, hold, reject, n_boot=300, seed=SEED) -> pd.DataFrame:
    """95% intervals by resampling whole people / cheating groups, so related days move together."""
    rng = np.random.default_rng(seed)
    idx_by_group = F.reset_index(drop=True).groupby("group").indices
    groups = list(idx_by_group)
    rows = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([idx_by_group[groups[i]] for i in pick])
        Fb = F.iloc[idx].reset_index(drop=True)
        if Fb.is_fraud.nunique() < 2:
            continue
        rows.append(holdout_metrics(Fb, score[idx], hold[idx], reject[idx]))
    b = pd.DataFrame(rows)
    return pd.DataFrame({"low": b.quantile(0.025), "high": b.quantile(0.975)})


def run_holdout(F, test_mask, train_mask=None, systems=SYSTEMS, n_boot=300):
    """Train every system on the training rows, score the locked test rows once, with bootstrap intervals."""
    train_mask = ~test_mask if train_mask is None else train_mask
    Ftr, Fte = F[train_mask].reset_index(drop=True), F[test_mask].reset_index(drop=True)
    table, decisions = {}, {}
    for name, system in systems.items():
        s, h, r = fit_and_decide(Ftr, Fte, system)
        point = holdout_metrics(Fte, s, h, r)
        ci = group_bootstrap(Fte, s, h, r, n_boot=n_boot)
        table[name] = {k: (f"{v:.3f}" if k == "PR-AUC" else f"{v:.2f}")
                       + (f" ({ci.loc[k, 'low']:.2f}–{ci.loc[k, 'high']:.2f})" if k in ci.index else "")
                       for k, v in point.items()}
        decisions[name] = (s, h, r, point, ci)
    return pd.DataFrame(table).T, decisions, Fte


# ------------------------------------------------------------------------------------- leakage audit
def leakage_audit(F, fold, test_mask) -> pd.DataFrame:
    """Checks that make leakage visible rather than assumed away."""
    g_by_fold = F.groupby("group").apply(lambda d: len(set(fold[d.index])), include_groups=False)
    checks = {
        "No person or cheating group is split across CV folds": bool((g_by_fold == 1).all()),
        "No person or cheating group is in both the training set and the locked test set":
            not (set(F.loc[test_mask, "group"]) & set(F.loc[~test_mask, "group"])),
        "Labels, money and ids are not model inputs":
            not ({"is_fraud", "label", "group", "account_id", "day", "day_rule_pay_rm", "day_fraud_pay_rm"} & set(FEATURES)),
        "Every row's features use only data up to its decision time (day end + 48 h)":
            "by construction in account_day_features (cumulative to the day; opens known by day + 2)",
    }
    return pd.DataFrame({"result": checks})


def single_feature_auc(F, top=8) -> pd.DataFrame:
    """A feature that alone separates cheats almost perfectly would point to a simulation artefact or a leak."""
    y = F.is_fraud.to_numpy()
    rows = {}
    for f in FEATURES:
        x = F[f].to_numpy(float)
        x = np.where(np.isnan(x), np.nanmedian(x), x)
        a = roc_auc_score(y, x)
        rows[f] = max(a, 1 - a)
    return pd.Series(rows).sort_values(ascending=False).head(top).round(3).to_frame("ROC-AUC of this feature alone")


# ------------------------------------------------------------------------------------- error analysis
def reasons(F_rows: pd.DataFrame, F_honest: pd.DataFrame, k=3) -> list[str]:
    """Plain-language reasons: the signals furthest beyond typical honest behaviour, in the suspicious direction."""
    out = []
    cols = [c for c in SIGNALS_HIGH + SIGNALS_LOW if c in PLAIN]
    med = F_honest[cols].median()
    q = F_honest[cols].quantile([0.25, 0.75])
    iqr = (q.loc[0.75] - q.loc[0.25]).replace(0, np.nan).fillna(F_honest[cols].std()).replace(0, 1e-6)
    sign = pd.Series({c: (1 if c in SIGNALS_HIGH else -1) for c in cols})
    z = ((F_rows[cols] - med) / iqr * sign).fillna(0)
    for _, r in z.iterrows():
        top = r[r > 1.5].sort_values(ascending=False).head(k)
        out.append("; ".join(PLAIN[c] for c in top.index) if len(top) else "nothing stands out")
    return out


SHORT = {"actions_per_active_day": "actions per active day", "frac_open_same_net": "opens on own network",
         "frac_open_by_user_device": "opens by other users' phones"}


def error_examples(F, score, extreme, hold, reject, n=6):
    """The worst false alarms (honest days rejected or held) and the costliest misses (cheat days paid)."""
    honest = (F.label == "honest").to_numpy()
    Fh = F[honest]
    view = F.assign(score=score, extreme_signals=extreme,
                    decision=np.where(reject, "reject", np.where(hold, "hold", "pay")),
                    honest_rm=F.day_rule_pay_rm - F.day_fraud_pay_rm)
    fp = view[honest & (hold | reject)].sort_values(["decision", "score"], ascending=[False, False]).head(n).copy()
    fp["why flagged"] = reasons(fp, Fh)
    fn = view[(F.is_fraud == 1).to_numpy() & ~(hold | reject)].sort_values("day_fraud_pay_rm", ascending=False).head(n).copy()
    fn["why it looked honest"] = [
        "; ".join(f"{name} {r[c]:.2f} (honest median {Fh[c].median():.2f})" for c, name in SHORT.items() if pd.notna(r[c]))
        for _, r in fn.iterrows()]
    fp_cols = ["account_id", "day", "trait", "decision", "score", "extreme_signals", "honest_rm", "why flagged"]
    fn_cols = ["account_id", "day", "label", "account_age_days", "score", "extreme_signals", "day_fraud_pay_rm", "why it looked honest"]
    return fp[[c for c in fp_cols if c in fp]].round(3), fn[fn_cols].round(3)


def leak_by_account_age(F, hold, reject, young_days=3) -> float:
    """Share of the cheat money still paid that falls on an account's first few days, before it has a history."""
    paid = ~(hold | reject)
    leaked = F.day_fraud_pay_rm.to_numpy() * paid
    return float(leaked[(F.account_age_days <= young_days).to_numpy()].sum() / max(leaked.sum(), 1e-9))


def misses_by_attack(F, hold, reject) -> pd.DataFrame:
    paid = ~(hold | reject)
    c = F[F.is_fraud == 1].assign(paid=paid[(F.is_fraud == 1).to_numpy()],
                                  leaked=lambda d: d.day_fraud_pay_rm * d.paid)
    t = c.groupby("label").agg(cheat_days=("paid", "size"), days_missed=("paid", "sum"),
                               rm_tried=("day_fraud_pay_rm", "sum"), rm_leaked=("leaked", "sum"))
    t["share of all leaked RM (%)"] = 100 * t.rm_leaked / max(t.rm_leaked.sum(), 1e-9)
    return t.sort_values("rm_leaked", ascending=False).round(2)


# ------------------------------------------------------------------------------------ cost of mistakes
COST_ASSUMPTIONS = {
    "reviewer_rm_per_hour": 15.0,          # trained part-time reviewer; Malaysia's minimum wage is about RM8.17/h (RM1,700/month)
    "review_min_per_held_day": 2.0,        # read the plain-language reasons, look at the photo or share log, decide
    "appeal_rate_rejected_honest": 0.5,    # half of honest people with a wrongly rejected day appeal
    "appeal_min": 5.0,                     # an appeal takes longer than a review
    "appeal_success_honest": 0.9,          # most honest appeals win; the rest of that money is lost to the shelter
    "held_cheat_caught_at_review": 0.9,    # reviewers stop 90% of the cheat money that is held for them
    "goodwill_rm_per_wrongly_rejected_person": 2.0,  # rough value of an honest person's next month of actions lost if
                                                     # they leave after a wrong rejection, times the chance they leave
}


def mistake_costs(F, hold, reject, A=COST_ASSUMPTIONS) -> dict:
    """RM cost of each kind of mistake, per RM1,000 of sponsor money the rules would pay out."""
    honest = (F.label == "honest").to_numpy()
    fraud_rm = F.day_fraud_pay_rm.to_numpy()
    honest_rm = (F.day_rule_pay_rm - F.day_fraud_pay_rm).to_numpy()
    total = F.day_rule_pay_rm.sum()
    k = 1000 / total
    paid = ~(hold | reject)
    wage = A["reviewer_rm_per_hour"] / 60
    rejected_honest_people = F.loc[reject & honest, "account_id"].nunique()
    leaked = (fraud_rm * paid).sum() + (fraud_rm * hold).sum() * (1 - A["held_cheat_caught_at_review"])
    review = hold.sum() * A["review_min_per_held_day"] * wage
    appeals = (reject & honest).sum() * A["appeal_rate_rejected_honest"]
    appeal_cost = appeals * A["appeal_min"] * wage
    honest_lost = (honest_rm * reject).sum() * (1 - A["appeal_rate_rejected_honest"] * A["appeal_success_honest"])
    goodwill = rejected_honest_people * A["goodwill_rm_per_wrongly_rejected_person"]
    parts = {"Cheat money paid (missed cheats)": leaked, "Reviewer time for held days": review,
             "Reviewer time for appeals": appeal_cost, "Honest money wrongly withheld": honest_lost,
             "Goodwill lost (honest people wrongly rejected)": goodwill}
    out = {kk: v * k for kk, v in parts.items()}
    out["Total cost per RM1,000"] = sum(out.values())
    return out


def threshold_sweep(F, score, extreme, holds=(0.01, 0.02, 0.03, 0.05, 0.08), rejects=(0.001, 0.0025, 0.005, 0.01)):
    """Total mistake cost per RM1,000 for different hold / reject lines (share of honest days above each line)."""
    rows = []
    for fh in holds:
        for fr in rejects:
            if fr >= fh:
                continue
            th, tr = thresholds(F, score, fpr_reject=fr, fpr_hold=fh)
            h, r = decide(score, extreme, th, tr)
            c = mistake_costs(F, h, r)
            rows.append({"hold line (honest days above it, %)": 100 * fh, "reject line (%)": 100 * fr,
                         "cheat money paid": c["Cheat money paid (missed cheats)"],
                         "review + appeals": c["Reviewer time for held days"] + c["Reviewer time for appeals"],
                         "honest money withheld + goodwill": c["Honest money wrongly withheld"]
                         + c["Goodwill lost (honest people wrongly rejected)"],
                         "total RM per RM1,000": c["Total cost per RM1,000"]})
    return pd.DataFrame(rows).sort_values("total RM per RM1,000").round(2).reset_index(drop=True)
