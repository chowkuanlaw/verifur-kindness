"""v6: payout policies for new accounts, tested on top of the fraud model's pay / hold / reject decisions.

The v5 error analysis found that most of the cheat money still paid falls on an account's first three days,
before it has a history for the model to read. These policies hold back part or all of a new account's money
until day 4, then let the account's day-4 decision (made with more history) settle it.

Every policy here works on the model's decisions for the locked test set, so the figures are as strict
as the section 8 holdout: lines drawn on training data only, people never seen in training.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .model import SEED

YOUNG_DAYS = 3            # an account's first three days (account_age_days 1-3)


def verified_visit_to_date(acts: pd.DataFrame, F: pd.DataFrame) -> np.ndarray:
    """Early trust: True once the account has a shelter visit with a valid QR scan nearby, on or before that day."""
    v = acts[(acts.action_type == "shelter_visit") & (acts.rule_ok == 1)].groupby("account_id").day.min()
    first = F.account_id.map(v)
    return (first.notna() & (first <= F.day)).to_numpy()


def signup_signals(acts: pd.DataFrame, F: pd.DataFrame, flagged: np.ndarray, burst_limit: float | None = None):
    """Two sign-up signals for each account-day, computed from raw activity (no labels).

    shares_with_flagged: the account uses a device or network that another account used, where that other
        account was held or rejected on an earlier day (only flags the system itself raised in F are used).
    signup_burst: how many other accounts started on the same day or the day either side AND used one of this
        account's first-day devices or networks on their own first day.
    Returns (shares_with_flagged bool array, burst count array).
    """
    first_day = acts.groupby("account_id").day.min()
    a = acts.assign(first_day=acts.account_id.map(first_day))
    # --- burst: accounts that started together on the same devices or networks
    fd = a[a.day == a.first_day]
    links = pd.concat([fd[["account_id", "first_day", "device_id"]].rename(columns={"device_id": "res"}),
                       fd[["account_id", "first_day", "net_id"]].rename(columns={"net_id": "res"})]).drop_duplicates()
    pairs = links.merge(links, on="res", suffixes=("", "_o"))
    pairs = pairs[(pairs.account_id != pairs.account_id_o) & ((pairs.first_day - pairs.first_day_o).abs() <= 1)]
    burst = pairs.groupby("account_id").account_id_o.nunique()
    burst_count = F.account_id.map(burst).fillna(0).to_numpy()
    # --- shares a device or network with an account the system flagged on an earlier day
    first_flag = F.loc[flagged].groupby("account_id").day.min()
    res = pd.concat([a[["account_id", "day", "device_id"]].rename(columns={"device_id": "res"}),
                     a[["account_id", "day", "net_id"]].rename(columns={"net_id": "res"})])
    res_first = res.groupby(["res", "account_id"]).day.min().reset_index()
    bad = res_first[res_first.account_id.isin(first_flag.index)].copy()
    bad["flag_day"] = bad.account_id.map(first_flag)
    bad["known"] = np.maximum(bad.day, bad.flag_day + 1)        # known from the day after the flag
    bad_by_res = bad.groupby("res").apply(lambda x: list(zip(x.account_id, x.known)), include_groups=False).to_dict()
    mine = res_first[res_first.res.isin(bad_by_res.keys())]
    hit = {}
    for r, acc, d0 in zip(mine.res, mine.account_id, mine.day):
        for other, known in bad_by_res[r]:
            if other != acc:
                day_from = max(d0, known)
                hit[acc] = min(hit.get(acc, 1 << 30), day_from)
    hit_day = F.account_id.map(hit)
    shares = (hit_day.notna() & (hit_day <= F.day)).to_numpy()
    return shares, burst_count


def apply_probation(F: pd.DataFrame, hold: np.ndarray, reject: np.ndarray, mode: str = "none",
                    cap_rm: float = 1.0, trusted: np.ndarray | None = None, targeted: np.ndarray | None = None,
                    young_days: int = YOUNG_DAYS, quiet: str = "recheck",
                    wait_rm: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Split each account-day's money into paid now / paid at day 4 / held for review / rejected.

    mode: "none" (v5 as deployed), "hold" (all of a new account's money waits until day 4),
          "cap" (pay up to cap_rm a day at once, the rest waits until day 4),
          "part" (only wait_rm of the day's money waits until day 4).
    trusted: rows where early trust lifts probation (e.g. after a verified shelter visit).
    targeted: if given, probation applies only to these rows (e.g. sign-up signals fired).
    wait_rm: with mode "part", the amount on each row that waits (e.g. only the day's pet-moment money).

    The money that waits is settled by the account's decision on its first day aged young_days + 1 or more:
    pay -> paid late; hold -> sent to a reviewer; reject -> rejected. An account with no later day
    (it stopped, or the period ended) is re-checked on day 4 with what is known by then (quiet="recheck",
    approximated here by the decision on its last early day) or sent to a reviewer (quiet="review").
    """
    n = len(F)
    total = F.day_rule_pay_rm.to_numpy(float)
    young = (F.account_age_days <= young_days).to_numpy()
    model_pay = ~(hold | reject)
    on = young & model_pay & (mode != "none")
    if trusted is not None:
        on &= ~trusted
    if targeted is not None:
        on &= targeted
    if mode == "cap":
        now = np.where(on, np.minimum(total, cap_rm), total * model_pay)
    elif mode == "part":
        now = np.where(on, total - np.minimum(wait_rm, total), total * model_pay)
    else:
        now = np.where(on, 0.0, total * model_pay)
    wait = np.where(on, total - now, 0.0)
    # the account's settling decision: first row with age > young_days
    dec = np.where(reject, 2, np.where(hold, 1, 0))
    V = pd.DataFrame({"account_id": F.account_id.to_numpy(), "age": F.account_age_days.to_numpy(), "dec": dec})
    later = V[V.age > young_days].sort_values("age").drop_duplicates("account_id").set_index("account_id").dec
    last_young = V[V.age <= young_days].sort_values("age").drop_duplicates("account_id", keep="last").set_index("account_id").dec
    fallback = F.account_id.map(last_young).fillna(1) if quiet == "recheck" else pd.Series(1, index=F.index)
    settle = F.account_id.map(later).fillna(fallback).to_numpy().astype(int)
    late = wait * (settle == 0)
    held = total * hold + wait * (settle == 1)
    rejected = total * reject + wait * (settle == 2)
    return {"now": now, "late": late, "held": held, "rejected": rejected, "on": on & (wait > 0),
            "rejected_day": reject | ((wait > 0) & (settle == 2))}


def probation_metrics(F: pd.DataFrame, out: dict) -> dict:
    """Money outcome. Fraud and honest money within an account-day are split in proportion."""
    total = F.day_rule_pay_rm.to_numpy(float)
    frac_fraud = np.divide(F.day_fraud_pay_rm.to_numpy(float), total, out=np.zeros(len(F)), where=total > 0)
    honest_mask = (F.label == "honest").to_numpy()
    money = ("now", "late", "held", "rejected")
    f = {k: (out[k] * frac_fraud).sum() for k in money}
    h = {k: (out[k] * (1 - frac_fraud)).sum() for k in money}
    paid = sum((out[k]).sum() for k in ("now", "late"))
    h_total = sum(h.values())
    f_total = sum(f.values())
    rej_people = F.loc[out["rejected_day"] & honest_mask, "account_id"].nunique()   # same count as holdout_metrics
    delayed_people = F.loc[out["on"] & honest_mask, "account_id"].nunique()
    n_honest = max(F.loc[honest_mask, "account_id"].nunique(), 1)
    return {
        "RM to cheats per RM1,000 paid": 1000 * (f["now"] + f["late"]) / max(paid, 1e-9),
        "Cheat money stopped (%)": 100 * (f["held"] + f["rejected"]) / max(f_total, 1e-9),
        "Cheat money paid at once (%)": 100 * f["now"] / max(f_total, 1e-9),
        "Honest money delayed for review (%)": 100 * h["held"] / max(h_total, 1e-9),
        "Honest money rejected (%)": 100 * h["rejected"] / max(h_total, 1e-9),
        "Honest money paid up to 3 days late (%)": 100 * h["late"] / max(h_total, 1e-9),
        "Honest people with some first-days money delayed (%)": 100 * delayed_people / n_honest,
        "Honest people with a rejected day (%)": 100 * rej_people / n_honest,
    }


def probation_bootstrap(F: pd.DataFrame, out: dict, n_boot=300, seed=SEED) -> pd.DataFrame:
    """95% intervals by resampling whole people and cheating groups."""
    rng = np.random.default_rng(seed)
    Fr = F.reset_index(drop=True)
    idx_by_group = Fr.groupby("group").indices
    groups = list(idx_by_group)
    rows = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([idx_by_group[groups[i]] for i in pick])
        Fb = Fr.iloc[idx].reset_index(drop=True)
        if Fb.is_fraud.nunique() < 2:
            continue
        rows.append(probation_metrics(Fb, {k: v[idx] for k, v in out.items()}))
    b = pd.DataFrame(rows)
    return pd.DataFrame({"low": b.quantile(0.025), "high": b.quantile(0.975)})


def worst_case_quiet_cheater(F: pd.DataFrame, daily_cap_rm: float, days: int, probation_cap_rm: float | None = None,
                             young_days: int = YOUNG_DAYS) -> dict:
    """What one quiet cheater account can take if it is never caught.

    Hard ceiling: the daily cap every day of the period. Realistic ceiling: to stay unseen it has to look like an
    honest user, so take what the busiest honest users (95th and 99th percentile) earn over the same period.
    """
    honest = F[F.label == "honest"]
    per_acct = honest.groupby("account_id").day_rule_pay_rm.sum()
    hard = daily_cap_rm * days
    if probation_cap_rm is not None:
        hard -= (daily_cap_rm - probation_cap_rm) * young_days
    return {"Hard ceiling, RM per account per 4 weeks": hard,
            "Busiest 5% of honest users, RM per 4 weeks (95th percentile)": float(per_acct.quantile(0.95)),
            "Busiest 1% of honest users, RM per 4 weeks (99th percentile)": float(per_acct.quantile(0.99)),
            "Median honest user, RM per 4 weeks": float(per_acct.median())}
