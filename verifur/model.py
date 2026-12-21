"""Fraud model training, validation and export for VeriFur Kindness."""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURES, FEATURES_BASE

SEED = 42


def make_logistic():
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                         LogisticRegression(C=0.3, class_weight="balanced", max_iter=3000))


def make_hgb():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=40,
                                          l2_regularization=1.0, class_weight="balanced", random_state=SEED)


LADDER = {
    "1. Logistic regression": (FEATURES_BASE, make_logistic),
    "2. Boosted trees": (FEATURES_BASE, make_hgb),
    "3. Boosted trees + graph features": (FEATURES, make_hgb),
}


def folds(F: pd.DataFrame, n_splits=5, seed=SEED):
    """Grouped by person or group: a click farm, ring or sock-puppet owner is never split across train and test."""
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold = np.zeros(len(F), dtype=int)
    for k, (_, te) in enumerate(cv.split(F, F.is_fraud, F.group)):
        fold[te] = k
    return fold


def oof_scores(F, features, make_model, fold, exclude_label=None):
    """Out-of-fold fraud scores. With exclude_label, that attack type is removed from every training set."""
    s = np.zeros(len(F))
    for k in np.unique(fold):
        tr = (fold != k)
        if exclude_label:
            tr &= (F.label != exclude_label).to_numpy()
        m = make_model().fit(F.loc[tr, features], F.loc[tr, "is_fraud"])
        s[fold == k] = m.predict_proba(F.loc[fold == k, features])[:, 1]
    return s


def thresholds(F, score, fpr_reject=0.005, fpr_hold=0.03):
    """Reject the riskiest 0.5% of honest account-days' score level; hold for review up to the 3% level."""
    hs = score[(F.label == "honest").to_numpy()]
    return float(np.quantile(hs, 1 - fpr_hold)), float(np.quantile(hs, 1 - fpr_reject))


def money_outcome(F, score, t_hold, t_reject):
    """What happens to the money if decisions follow these thresholds (rules still apply first)."""
    pay = score < t_hold
    hold = (score >= t_hold) & (score < t_reject)
    reject = score >= t_reject
    fraud_rm = F.day_fraud_pay_rm.to_numpy()
    honest_rm = (F.day_rule_pay_rm - F.day_fraud_pay_rm).to_numpy()
    paid = (F.day_rule_pay_rm.to_numpy() * pay).sum()
    honest_mask = (F.label == "honest").to_numpy()
    rejected_honest_accts = F.loc[reject & honest_mask, "account_id"].nunique()
    return {
        "RM to cheats per RM1,000 paid": 1000 * (fraud_rm * pay).sum() / max(paid, 1e-9),
        "Cheat money stopped (%)": 100 * (fraud_rm * ~pay).sum() / max(fraud_rm.sum(), 1e-9),
        "Honest money delayed for review (%)": 100 * (honest_rm * hold).sum() / max(honest_rm.sum(), 1e-9),
        "Honest money rejected (%)": 100 * (honest_rm * reject).sum() / max(honest_rm.sum(), 1e-9),
        "Honest people with a rejected day (%)": 100 * rejected_honest_accts / max(F.loc[honest_mask, "account_id"].nunique(), 1),
    }


def ranking_metrics(F, score):
    y = F.is_fraud.to_numpy()
    honest = (F.label == "honest").to_numpy()
    t1 = np.quantile(score[honest], 0.99)
    return {"PR-AUC": average_precision_score(y, score), "ROC-AUC": roc_auc_score(y, score),
            "Recall at 1% honest false alarms": float((score[y == 1] >= t1).mean())}


def recall_by_attack(F, score, fpr=0.01):
    t = np.quantile(score[(F.label == "honest").to_numpy()], 1 - fpr)
    att = F[F.is_fraud == 1]
    return att.assign(caught=score[F.is_fraud.to_numpy() == 1] >= t).groupby("label").caught.mean()


# ------------------------------------------------------------------------------- extreme-signal layer
# Directions: for these features a HIGH value is suspicious ...
SIGNALS_HIGH = ["night_frac", "frac_net_datacenter", "frac_dev_emulator", "max_accts_per_device", "max_accts_per_net",
                "frac_open_fast", "frac_open_same_net", "frac_open_datacenter", "frac_open_desktop",
                "photo_near_dup_rate", "photo_exif_missing_rate", "frac_rule_failed", "frac_open_by_user_device",
                "reciprocity", "reciprocity_strangers", "out_opens_per_active_day",
                "stranger_partners", "circle_closure", "partner_repeat_days", "closed_circle_partners",
                "actions_per_active_day",
                "opens_per_share"]
# ... and for these a LOW value is suspicious.
SIGNALS_LOW = ["gap_cv_mean", "opener_diversity", "quiz_mean_log_ms", "quiz_cv", "mean_log_open_delay_s"]


# v6 volume-free signals (only used when v6=True, so the v5 extreme layer is unchanged)
SIGNALS_HIGH_V6 = ["partner_cosession_frac", "quiz_twin_rate", "top_opener_share"]
SIGNALS_LOW_V6 = ["gap_cv_all"]

_CMP = {"above": np.greater, "at_or_above": np.greater_equal,
        "below": np.less, "at_or_below": np.less_equal}


# Signals that are shares or ratios, so they cannot go below 0 or above 1.
BOUNDED_0_1 = {"night_frac", "frac_net_datacenter", "frac_dev_emulator", "frac_open_fast", "frac_open_same_net",
               "frac_open_datacenter", "frac_open_desktop", "photo_near_dup_rate", "photo_exif_missing_rate",
               "frac_rule_failed", "frac_open_by_user_device", "reciprocity", "reciprocity_strangers",
               "circle_closure", "opener_diversity", "partner_cosession_frac", "quiz_twin_rate", "top_opener_share"}


def _one_limit(x: np.ndarray, high: bool, q: float, max_tie_rate: float, bounded: bool = False):
    """Limit for one signal, learned from honest values only.

    Bounded signals (shares, reciprocity) often have many honest values piled on the cap,
    e.g. reciprocity = 1.0. Then the 99.5th percentile *is* the cap and "above the limit"
    can never happen, so the signal is silently dead. In that case we flag "at or above"
    instead, but only if few honest account-days sit there; otherwise the signal is
    switched off and reported as such, rather than firing on lots of honest people.
    """
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return ("off", float("nan"))
    v = float(np.quantile(x, q if high else 1 - q))
    strict, inclusive = ("above", "at_or_above") if high else ("below", "at_or_below")
    cap = (1.0 if high else 0.0) if bounded else None
    if cap is None or v != cap:
        return (strict, v)          # normal case: values beyond the limit are possible
    # The limit sits on the cap, so "beyond" is impossible and the signal would be dead.
    if _CMP[inclusive](x, v).mean() <= max_tie_rate:
        return (inclusive, v)
    return ("off", v)


def signal_limits(F_honest: pd.DataFrame, q=0.995, max_tie_rate=0.01, v6=False) -> dict:
    """Per-signal limits: the level only about 0.5% of honest account-days go beyond.

    Each value is (rule, limit) with rule one of above / at_or_above / below / at_or_below / off.
    """
    def one(f, high):
        return _one_limit(F_honest[f].to_numpy(dtype=float), high, q, max_tie_rate, f in BOUNDED_0_1)
    lim = {f: one(f, True) for f in SIGNALS_HIGH + (SIGNALS_HIGH_V6 if v6 else [])}
    lim.update({f: one(f, False) for f in SIGNALS_LOW + (SIGNALS_LOW_V6 if v6 else [])})
    return lim


def count_extreme(F: pd.DataFrame, limits: dict) -> np.ndarray:
    c = np.zeros(len(F), dtype=int)
    for f, (rule, v) in limits.items():
        if rule == "off":
            continue
        x = F[f].to_numpy(dtype=float)
        with np.errstate(invalid="ignore"):
            c += np.nan_to_num(_CMP[rule](x, v), nan=0).astype(int)
    return c


def limits_table(limits: dict, F_honest: pd.DataFrame) -> pd.DataFrame:
    """How each signal's limit works, and how often it fires on honest account-days."""
    rows = []
    for f, (rule, v) in limits.items():
        x = F_honest[f].to_numpy(dtype=float)
        with np.errstate(invalid="ignore"):
            rate = float(np.nan_to_num(_CMP[rule](x, v), nan=0).mean()) if rule != "off" else 0.0
        rows.append({"signal": f, "rule": rule, "limit": round(v, 4), "honest days flagged (%)": round(100 * rate, 2)})
    return pd.DataFrame(rows).set_index("signal")


def oof_extreme(F, fold, q=0.995):
    """Out-of-fold counts: limits are learned from honest training rows only, so no attack labels are used."""
    c = np.zeros(len(F), dtype=int)
    for k in np.unique(fold):
        tr = (fold != k) & (F.label == "honest").to_numpy()
        c[fold == k] = count_extreme(F[fold == k], signal_limits(F[tr], q))
    return c


def decide(score, extreme, t_hold, t_reject, hold_signals=2, reject_signals=3):
    """Pay / hold / reject for each account-day. Either layer can raise a flag."""
    reject = (score >= t_reject) | (extreme >= reject_signals)
    hold = ~reject & ((score >= t_hold) | (extreme >= hold_signals))
    return hold, reject


def money_outcome_flags(F, hold, reject):
    pay = ~(hold | reject)
    fraud_rm = F.day_fraud_pay_rm.to_numpy()
    honest_rm = (F.day_rule_pay_rm - F.day_fraud_pay_rm).to_numpy()
    paid = (F.day_rule_pay_rm.to_numpy() * pay).sum()
    honest_mask = (F.label == "honest").to_numpy()
    return {
        "RM to cheats per RM1,000 paid": 1000 * (fraud_rm * pay).sum() / max(paid, 1e-9),
        "Cheat money stopped (%)": 100 * (fraud_rm * ~pay).sum() / max(fraud_rm.sum(), 1e-9),
        "Honest money delayed for review (%)": 100 * (honest_rm * hold).sum() / max(honest_rm.sum(), 1e-9),
        "Honest money rejected (%)": 100 * (honest_rm * reject).sum() / max(honest_rm.sum(), 1e-9),
        "Honest people with a rejected day (%)": 100 * F.loc[reject & honest_mask, "account_id"].nunique()
                                                 / max(F.loc[honest_mask, "account_id"].nunique(), 1),
    }


# ------------------------------------------------------------------------------------------- export
def export_hgb(clf: HistGradientBoostingClassifier, features: list[str]) -> dict:
    """Dump the boosted trees to plain JSON so a serverless function can score without scikit-learn."""
    trees = []
    for it in clf._predictors:
        nodes = it[0].nodes
        trees.append({"f": nodes["feature_idx"].astype(int).tolist(),
                      "t": [float(x) for x in nodes["num_threshold"]],
                      "m": nodes["missing_go_to_left"].astype(int).tolist(),
                      "l": nodes["left"].astype(int).tolist(), "r": nodes["right"].astype(int).tolist(),
                      "leaf": nodes["is_leaf"].astype(int).tolist(),
                      "v": [float(x) for x in nodes["value"]]})
    base = float(np.ravel(clf._baseline_prediction)[0])
    return {"type": "hgb_binary_logit", "features": features, "baseline": base, "trees": trees}


def score_exported(model: dict, X: pd.DataFrame) -> np.ndarray:
    """Pure-Python scorer, the same algorithm the server function uses."""
    cols = [X[f].to_numpy(dtype=float) for f in model["features"]]
    out = np.empty(len(X))
    for i in range(len(X)):
        raw = model["baseline"]
        for t in model["trees"]:
            n = 0
            while not t["leaf"][n]:
                x = cols[t["f"][n]][i]
                go_left = t["m"][n] == 1 if math.isnan(x) else x <= t["t"][n]
                n = t["l"][n] if go_left else t["r"][n]
            raw += t["v"][n]
        out[i] = 1 / (1 + math.exp(-raw))
    return out


def _json_safe(x):
    """Strict JSON: JavaScript's JSON.parse rejects Infinity and NaN, which json.dump writes by default."""
    if isinstance(x, float):
        return None if math.isnan(x) else (1e308 if x == math.inf else (-1e308 if x == -math.inf else x))
    if isinstance(x, dict):
        return {k: _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]
    return x


def save_model(model: dict, path, t_hold, t_reject, metrics: dict):
    model = dict(model, thresholds={"hold": t_hold, "reject": t_reject}, validation=metrics)
    with open(path, "w") as f:
        json.dump(_json_safe(model), f, allow_nan=False)
