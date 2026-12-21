"""How much each part of the fraud model adds: feature groups added one at a time, and each group left out.

Every system goes through the same train-only pipeline as the deployed one (evaluate.fit_and_decide): scores,
thresholds and honest signal limits are learned on the training groups and applied once to locked groups.
One locked split holds only one ring, farm and bot operator, so each row is averaged over several
different locked splits (split_holdout with different seeds), with the spread across splits shown.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .evaluate import fit_and_decide, holdout_metrics, split_holdout
from .features import FEATURES, FEATURES_GRAPH
from .model import SEED, count_extreme, decide, folds, make_hgb, oof_scores, signal_limits, thresholds

FEATURE_GROUPS = {
    "Volume and timing": ["account_age_days", "active_days", "actions_per_active_day", "night_frac",
                          "hour_entropy", "gap_cv_mean"],
    "Device and network": ["n_devices", "max_accts_per_device", "max_accts_per_net", "frac_net_datacenter",
                           "frac_dev_emulator", "frac_dev_desktop"],
    "Who opens the shared links": ["share_frac", "opens_per_share", "frac_open_fast", "mean_log_open_delay_s",
                                   "frac_open_same_net", "frac_open_datacenter", "opener_diversity",
                                   "frac_open_desktop"],
    "Photo, quiz and rule signals": ["photo_near_dup_rate", "photo_exif_missing_rate", "photo_mean_age_h",
                                     "quiz_mean_log_ms", "quiz_cv", "frac_rule_failed"],
    "Link-partner graph": list(FEATURES_GRAPH),
}
assert sorted(sum(FEATURE_GROUPS.values(), [])) == sorted(FEATURES), "groups must cover the 34 features exactly"

KEYS = ["RM to cheats per RM1,000 paid", "Honest money delayed for review (%)", "Honest money rejected (%)",
        "Cheating days caught (%)", "PR-AUC"]


def stepwise_systems() -> dict:
    """Rules only, then each feature group added in turn (boosted trees), then the extreme-signal layer."""
    out, feats = {"Rules only": None}, []
    for i, (name, cols) in enumerate(FEATURE_GROUPS.items()):
        feats = feats + cols
        out[("" if i == 0 else "+ ") + name] = (list(feats), make_hgb, False)
    out["+ Extreme-signal layer (deployed)"] = (list(FEATURES), make_hgb, True)
    return out


def leave_one_out_systems() -> dict:
    """The deployed system, then the deployed system with one part removed."""
    out = {"Deployed (all parts)": (list(FEATURES), make_hgb, True)}
    for name, cols in FEATURE_GROUPS.items():
        out[f"Without {name.lower()}"] = ([f for f in FEATURES if f not in cols], make_hgb, True)
    out["Without the extreme-signal layer"] = (list(FEATURES), make_hgb, False)
    return out


def split_seeds(n_other=5) -> list[int]:
    """The notebook's locked split plus n_other of the extra splits it already reports."""
    return [SEED + 1] + [SEED + 101 + i for i in range(n_other)]


def _limits(F_honest: pd.DataFrame, feats: list[str]) -> dict:
    """Honest signal limits, keeping only the signals whose feature is part of this system."""
    return {k: v for k, v in signal_limits(F_honest).items() if k in feats}


def decide_subset(Ftr: pd.DataFrame, Fte: pd.DataFrame, system):
    """evaluate.fit_and_decide, except that a removed feature group also leaves the extreme-signal layer."""
    if system is None or isinstance(system, str) or not system[2]:
        return fit_and_decide(Ftr, Fte, system)
    feats, mk, _ = system
    inner = folds(Ftr)
    s_tr = np.zeros(len(Ftr))
    for k in np.unique(inner):
        m = mk().fit(Ftr.loc[inner != k, feats], Ftr.loc[inner != k, "is_fraud"])
        s_tr[inner == k] = m.predict_proba(Ftr.loc[inner == k, feats])[:, 1]
    th, tr = thresholds(Ftr, s_tr)
    s_te = mk().fit(Ftr[feats], Ftr.is_fraud).predict_proba(Fte[feats])[:, 1]
    ext = count_extreme(Fte, _limits(Ftr[(Ftr.label == "honest").to_numpy()], feats))
    hold, reject = decide(s_te, ext, th, tr)
    return s_te, hold, reject


def unseen_catch(F: pd.DataFrame, system, fold=None) -> dict:
    """The unseen-attack test for one system: each strategy removed from training, share of its days caught
    (model at the 1% honest false-alarm level, plus two extreme signals when the layer is on)."""
    if system is None or isinstance(system, str):
        return {"Unseen attacks caught (average of 6)": np.nan, "Unseen attacks caught (worst)": np.nan}
    feats, mk, use_extreme = system
    fold = folds(F) if fold is None else fold
    honest = (F.label == "honest").to_numpy()
    ext = np.zeros(len(F), int)
    if use_extreme:
        for k in np.unique(fold):
            tr = (fold != k) & honest
            ext[fold == k] = count_extreme(F[fold == k], _limits(F[tr], feats))
    rates = {}
    for att in sorted(set(F.label) - {"honest"}):
        m = (F.label == att).to_numpy()
        s = oof_scores(F, feats, mk, fold, exclude_label=att)
        t1 = np.quantile(s[honest], 0.99)
        rates[att] = float(((s[m] >= t1) | (ext[m] >= 2)).mean())
    return {"Unseen attacks caught (average of 6)": 100 * np.mean(list(rates.values())),
            "Unseen attacks caught (worst)": 100 * min(rates.values()),
            "worst strategy": min(rates, key=rates.get), **{f"unseen: {k}": 100 * v for k, v in rates.items()}}


def run_ablation(F: pd.DataFrame, systems: dict, seeds=None, unseen=True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mean and spread of each metric over several locked splits. Returns (summary, per-split rows)."""
    rows = []
    for s in (split_seeds() if seeds is None else seeds):
        test = split_holdout(F, seed=s)
        Ftr, Fte = F[~test].reset_index(drop=True), F[test].reset_index(drop=True)
        for name, system in systems.items():
            sc, h, r = decide_subset(Ftr, Fte, system)
            m = holdout_metrics(Fte, sc, h, r)
            rows.append({"system": name, "split": int(s), **{k: m.get(k, np.nan) for k in KEYS}})
    per = pd.DataFrame(rows)
    order = list(systems)
    g = per.groupby("system")[KEYS]
    summary = g.mean().loc[order]
    lo, hi = g.min().loc[order], g.max().loc[order]
    summary["RM to cheats: range over splits"] = [f"{a:.2f}–{b:.2f}" for a, b in
                                                   zip(lo[KEYS[0]], hi[KEYS[0]])]
    if unseen:
        fold = folds(F)
        u = pd.DataFrame({name: unseen_catch(F, system, fold) for name, system in systems.items()}).T
        summary = summary.join(u)
    return summary, per


def gain_table(summary: pd.DataFrame, reference: str | None = None, stepwise: bool = True) -> pd.DataFrame:
    """Plain table: each row's metrics and what it changes against the row before (stepwise) or the reference."""
    t = summary.copy()
    k = KEYS[0]
    if stepwise:
        t["Change in RM to cheats"] = t[k].diff()
    else:
        t["Change in RM to cheats"] = t[k] - t.loc[reference, k]
    return t
