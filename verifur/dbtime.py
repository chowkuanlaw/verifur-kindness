"""How many hours a day the database must be awake, from the simulated activity itself.

Neon Postgres suspends after 5 idle minutes and is billed per hour awake, so the cost depends on how the
requests that reach the database are spread over the day, not on how many there are. We replay the simulated
honest participants' real timestamps (actions and link opens) for a funnel of 1,000 sign-ups and count the
hours in which the database would be awake, for two designs:

  as built       every page view reads the database (state, feed, sponsor and shelter pages, the user's page)
  browser-first  public pages come from the CDN cache (refilled at most once an hour per page); the user's own
                 page is fetched once a day and kept in the browser; only writes (actions, link opens, sign-in)
                 and the nightly settlement reach the database
  writes queued  browser-first, and the server writes each time-stamped action and link open to a small queue
                 (a key-value store) that the nightly settlement moves into Postgres in one batch

Writes cannot move to the browser: the server must time-stamp each action and link open itself, because the
fraud model's timing signals would be worthless if the phone reported its own times.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

IDLE_MIN = 5            # Neon scale-to-zero delay
SETTLE_MIN = 10         # nightly settlement run, minutes awake
PUBLIC_ROUTES = 5       # state, feed, sponsor, shelter, quiz questions
EXTRA_VIEWS_PER_DAY = 2 # page views per active person-day that are not at an action (browsing, checking totals)


def _awake_minutes(t_min: np.ndarray, idle=IDLE_MIN) -> float:
    """Minutes covered by the union of [t, t + idle) for event times in minutes."""
    if len(t_min) == 0:
        return 0.0
    t = np.sort(t_min)
    end = t + idle
    total, cur_s, cur_e = 0.0, t[0], end[0]
    for s, e in zip(t[1:], end[1:]):
        if s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    return total + (cur_e - cur_s)


def funnel_events(sim: dict, share_act: float, activity: float, n_signups=1000, seed=0):
    """Actions and link opens of `share_act * n_signups` honest people, each action kept with prob `activity`."""
    rng = np.random.default_rng(seed)
    acc, act, opn = sim["accounts"], sim["actions"], sim["opens"]
    honest = acc.loc[acc.label == "honest", "account_id"].to_numpy()
    n = int(round(share_act * n_signups))
    pick = rng.choice(honest, size=min(n, len(honest)), replace=n > len(honest))
    a = act[act.account_id.isin(set(pick))]
    a = a[rng.random(len(a)) < activity]
    o = opn[opn.share_id.isin(set(a.action_id))]
    t0 = act.ts.min().normalize()
    to_min = lambda s: ((s - t0).dt.total_seconds() / 60).to_numpy()
    return a.assign(t=to_min(a.ts)), to_min(o.ts), t0


def awake_hours_per_day(sim: dict, share_act: float, activity: float, design: str, days: int, seed=0) -> dict:
    rng = np.random.default_rng(seed + 1)
    a, opens_t, t0 = funnel_events(sim, share_act, activity, seed=seed)
    acts_t = a.t.to_numpy()
    a = a.assign(day=(a.t // 1440).astype(int))
    pd_ = a.groupby(["account_id", "day"]).t.agg(["min", "max"]).reset_index()
    # page views that are not at an action: uniform between an hour before the person's first and an hour after
    # their last action that day
    lo, hi = pd_["min"].to_numpy() - 60, pd_["max"].to_numpy() + 60
    extra = np.concatenate([rng.uniform(lo, hi) for _ in range(EXTRA_VIEWS_PER_DAY)]) if len(pd_) else np.array([])
    settle = np.array([d * 1440 + 10 + k for d in range(days) for k in range(SETTLE_MIN)], dtype=float)  # 00:10
    if design == "as built":
        events = np.concatenate([acts_t, opens_t, extra, settle])
        db_reads = len(acts_t) * 2 + len(extra) + len(opens_t)
    elif design == "browser-first":
        first_view = pd_["min"].to_numpy()                                   # the user's own page, once a day
        views = np.sort(np.concatenate([acts_t, extra]))
        hours = np.unique((views // 60).astype(int))                         # a cache refill in each busy hour
        refills = np.array([views[np.searchsorted(views, h * 60)] for h in hours]) if len(views) else np.array([])
        events = np.concatenate([acts_t, opens_t, first_view, refills, settle])
        db_reads = len(first_view) + PUBLIC_ROUTES * len(refills) + len(opens_t)
    elif design == "writes queued":
        first_view = pd_["min"].to_numpy()
        views = np.sort(np.concatenate([acts_t, extra]))
        hours = np.unique((views // 60).astype(int))
        refills = np.array([views[np.searchsorted(views, h * 60)] for h in hours]) if len(views) else np.array([])
        events = np.concatenate([first_view, refills, settle])
        db_reads = len(first_view) + PUBLIC_ROUTES * len(refills)
    else:
        raise ValueError(design)
    events = events[(events >= 0) & (events < days * 1440)]
    hrs = _awake_minutes(events) / 60 / days
    per_day = 30 / days                                              # per month
    return {"database awake (hours/day)": hrs, "database reads per month": db_reads * per_day,
            "writes per month": (len(acts_t) + len(opens_t)) * per_day}


def neon_month_usd(hours_per_day: float, storage_gb: float, cu=0.25, cu_hr=0.106, gb_month=0.35,
                   free_cu_hours=100.0, free_gb=1.0) -> tuple[float, str]:
    """Neon cost per month: free if within the Free plan's 100 CU-hours and 1 GB, else Launch list prices."""
    cu_hours = hours_per_day * 30 * cu
    if cu_hours <= free_cu_hours and storage_gb <= free_gb:
        return 0.0, f"Free plan ({cu_hours:.0f} of 100 CU-hours)"
    return cu_hours * cu_hr + storage_gb * gb_month, f"Launch plan ({cu_hours:.0f} CU-hours)"
