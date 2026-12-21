"""Verification rules and account-day fraud features for VeriFur Kindness.

Decisions are made per account per day, 48 hours after the day ends (the "hold" window), using
only information available by then: all of the account's actions up to that day, and link opens
up to 48 hours after it. This is what the live server can compute, so there is no look-ahead.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .simulator import ACTION_PRICE_RM, DAILY_CAP_RM

SHARE_MIN_OPENERS = 2
QUIZ_MIN_MEAN_MS = 1000
PHOTO_MAX_AGE_H = 24
PET_MIN_PROB = 0.5
NEAR_DUP_BITS = 3


def _popcount64(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.uint64)
    c = np.zeros(x.shape, dtype=np.int64)
    for _ in range(64):
        c += (x & np.uint64(1)).astype(np.int64)
        x >>= np.uint64(1)
    return c


def photo_duplicate_flags(actions: pd.DataFrame) -> pd.DataFrame:
    """For each pet moment: exact and near (<= NEAR_DUP_BITS bits) duplicate of an EARLIER photo by another account."""
    pm = actions.loc[actions.action_type == "pet_moment", ["action_id", "account_id", "ts", "photo_hash"]]
    pm = pm.sort_values("ts").reset_index(drop=True)
    hashes = pm.photo_hash.astype("int64").to_numpy().astype(np.uint64)
    owners = pm.account_id.to_numpy()
    exact = np.zeros(len(pm), dtype=int); near = np.zeros(len(pm), dtype=int)
    for i in range(1, len(pm)):
        other = owners[:i] != owners[i]
        if not other.any():
            continue
        prev = hashes[:i][other]
        d = _popcount64(prev ^ hashes[i])
        exact[i] = int((d == 0).any()); near[i] = int((d <= NEAR_DUP_BITS).any())
    return pd.DataFrame({"action_id": pm.action_id, "dup_exact": exact, "dup_near": near})


def apply_rules(sim: dict) -> pd.DataFrame:
    """Rules-only verification (the baseline every model must beat). Returns actions with `rule_pay_rm`."""
    acts, opens = sim["actions"].copy(), sim["opens"]
    acts["day"] = (acts.ts - acts.ts.min().normalize()).dt.days
    own_devices = acts.groupby("account_id").device_id.agg(set)
    o = opens.merge(acts[["action_id", "account_id", "ts"]].rename(columns={"action_id": "share_id", "ts": "share_ts"}),
                    on="share_id")
    o = o[o.ts <= o.share_ts + pd.Timedelta(hours=48)]
    o = o[[d not in own_devices.get(a, set()) for d, a in zip(o.device_id, o.account_id)]]
    openers = o.groupby("share_id").device_id.nunique()
    acts["n_openers"] = acts.action_id.map(openers).fillna(0)
    dups = photo_duplicate_flags(acts)
    acts = acts.merge(dups, on="action_id", how="left")
    ok = pd.Series(False, index=acts.index)
    t = acts.action_type
    ok |= (t == "share_pet") & (acts.n_openers >= SHARE_MIN_OPENERS)
    ok |= (t == "pet_moment") & (acts.pet_prob >= PET_MIN_PROB) & (acts.dup_near != 1) & \
          ((acts.photo_age_h <= PHOTO_MAX_AGE_H) | acts.photo_age_h.isna())
    ok |= (t == "myth_quiz") & (acts.quiz_mean_ms >= QUIZ_MIN_MEAN_MS)
    ok |= (t == "shelter_visit") & (acts.qr_ok == 1) & (acts.distance_km <= 1.0)
    acts["rule_ok"] = ok.astype(int)
    # one quiz and one pet moment per day, then the daily cap
    acts = acts.sort_values("ts")
    first_of_kind = ~acts.duplicated(["account_id", "day", "action_type"]) | acts.action_type.isin(["share_pet", "shelter_visit"])
    acts["price_rm"] = acts.action_type.map(ACTION_PRICE_RM) * (acts.rule_ok * first_of_kind)
    acts["cum_rm"] = acts.groupby(["account_id", "day"]).price_rm.cumsum()
    acts["rule_pay_rm"] = np.clip(DAILY_CAP_RM - (acts.cum_rm - acts.price_rm), 0, acts.price_rm)
    return acts.drop(columns=["cum_rm"]).reset_index(drop=True)


FEATURES_BASE = [
    "account_age_days", "active_days", "actions_per_active_day", "night_frac", "hour_entropy", "gap_cv_mean",
    "n_devices", "max_accts_per_device", "max_accts_per_net", "frac_net_datacenter", "frac_dev_emulator",
    "frac_dev_desktop", "share_frac", "opens_per_share", "frac_open_fast", "mean_log_open_delay_s",
    "frac_open_same_net", "frac_open_datacenter", "opener_diversity", "frac_open_desktop",
    "photo_near_dup_rate", "photo_exif_missing_rate", "photo_mean_age_h", "quiz_mean_log_ms", "quiz_cv",
    "frac_rule_failed"]
FEATURES_GRAPH = ["frac_open_by_user_device", "reciprocity", "reciprocity_strangers", "out_opens_per_active_day"]
# Ring features: a closed group of strangers (no shared network) opening each other's links, day after day.
FEATURES_RING = ["stranger_partners", "circle_closure", "partner_repeat_days", "closed_circle_partners"]
CLOSED_CIRCLE_MIN_USER_OPENS = 0.95   # rings cannot get outsiders to open their links
FEATURES_GRAPH = FEATURES_GRAPH + FEATURES_RING
FEATURES = FEATURES_BASE + FEATURES_GRAPH
# v6: features that do not count actions, aimed at cheaters who copy honest volumes (the "mimic").
# They are computed alongside the others but only the v6 model uses them, so v5 results are unchanged.
FEATURES_NOVOLUME = ["partner_cosession_frac", "quiz_twin_rate", "top_opener_share", "gap_cv_all"]
FEATURES_V6 = FEATURES + FEATURES_NOVOLUME
COSESSION_MIN = 15          # two accounts acting within 15 minutes of each other count as "in one sitting"


def _entropy(counts):
    p = counts / counts.sum()
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def account_day_features(sim: dict, acts: pd.DataFrame) -> pd.DataFrame:
    """One row per (account, day with actions). Cumulative to that day; opens to day end + 48 h."""
    accounts, opens, devices, nets = sim["accounts"], sim["opens"], sim["devices"], sim["networks"]
    dtype = devices.set_index("device_id").device_type
    ntype = nets.set_index("net_id").net_type
    t0 = acts.ts.min().normalize()
    a = acts.copy()
    a["hour"] = a.ts.dt.hour + a.ts.dt.minute / 60
    a["dev_type"] = a.device_id.map(dtype); a["net_type"] = a.net_id.map(ntype)

    days = sorted(a.day.unique())
    # device / network -> accounts, by first day seen
    dev_first = a.groupby(["device_id", "account_id"]).day.min().reset_index()
    net_first = a.groupby(["net_id", "account_id"]).day.min().reset_index()
    dev_owner = a.drop_duplicates("device_id").set_index("device_id").account_id

    o = opens.merge(a[["action_id", "account_id", "ts", "net_id", "day"]]
                    .rename(columns={"action_id": "share_id", "ts": "share_ts", "net_id": "share_net"}), on="share_id")
    o["delay_s"] = (o.ts - o.share_ts).dt.total_seconds().clip(lower=1)
    o["open_dev_type"] = o.device_id.map(dtype); o["open_net_type"] = o.net_id.map(ntype)
    o["opener_acct"] = o.device_id.map(dev_owner)
    o["by_user_device"] = (o.opener_acct.notna() & (o.opener_acct != o.account_id)).astype(int)
    o["avail_day"] = ((o.ts - t0).dt.total_seconds() // 86400).astype(int)   # day the open is known

    acct_nets = net_first.groupby("account_id")[["net_id", "day"]].apply(lambda x: list(zip(x.net_id, x.day))).to_dict()
    def nets_to(acc, d):
        return {n for n, dd in acct_nets.get(acc, []) if dd <= d}
    # Who-opens-whom between accounts, with the first day each pair is known (share day <= d, open known by d + 2).
    ue = o[o.opener_acct.notna() & (o.opener_acct != o.account_id)]
    known = np.maximum(ue.day.to_numpy(), ue.avail_day.to_numpy() - 2)
    pair_known = {}
    for x, y, k in zip(ue.opener_acct.to_numpy(), ue.account_id.to_numpy(), known):
        key = (x, y) if x < y else (y, x)
        if k < pair_known.get(key, 1 << 30):
            pair_known[key] = int(k)
    # v6: link partners (anyone who opened my links or whose links I opened), with the day each pair became known
    partners_of = {}
    for (x, y), k in pair_known.items():
        partners_of.setdefault(x, []).append((y, k)); partners_of.setdefault(y, []).append((x, k))
    ts_ns = {acc: g.ts.sort_values().to_numpy().astype("datetime64[ns]").astype(np.int64) for acc, g in a.groupby("account_id")}
    day_of = {acc: np.sort(g.day.to_numpy()) for acc, g in a.groupby("account_id")}   # same order as ts (days follow ts)
    qz_all = a[(a.action_type == "myth_quiz") & a.quiz_wrong_mask.notna()] if "quiz_wrong_mask" in a.columns else a.iloc[0:0]
    quiz_masks = {acc: set(zip(g.day, g.quiz_wrong_mask.astype(int))) for acc, g in qz_all.groupby("account_id")}
    win_ns = COSESSION_MIN * 60 * 1_000_000_000
    empty_o = o.iloc[0:0]
    o_by_sharer = dict(tuple(o.groupby("account_id")))
    o_by_opener = dict(tuple(o[o.opener_acct.notna() & (o.opener_acct != o.account_id)].groupby("opener_acct")))
    rows = []
    for acct, g in a.groupby("account_id", sort=False):
        g = g.sort_values("ts")
        go = o_by_sharer.get(acct, empty_o)
        outgoing = o_by_opener.get(acct, empty_o)
        my_devs = set(g.device_id); my_nets = set(g.net_id)
        df_all = dev_first[dev_first.device_id.isin(my_devs)]
        nf_all = net_first[net_first.net_id.isin(my_nets)]
        for d in sorted(g.day.unique()):
            h = g[g.day <= d]
            act_days = h.day.nunique()
            today = h[h.day == d]
            gaps = []
            for _, gd in h.groupby("day"):
                if len(gd) >= 3:
                    s = gd.ts.diff().dt.total_seconds().dropna()
                    gaps.append(s.std() / max(s.mean(), 1))
            df_ = df_all[df_all.day <= d]
            nf_ = nf_all[nf_all.day <= d]
            ho = go[(go.day <= d) & (go.avail_day <= d + 2)]
            shares = (h.action_type == "share_pet").sum()
            pm = h[h.action_type == "pet_moment"]; qz = h[h.action_type == "myth_quiz"]
            opened_me = set(ho.opener_acct.dropna()) - {acct}
            out_h = outgoing[(outgoing.avail_day <= d + 2) & (outgoing.day <= d)]
            i_opened = set(out_h.account_id)
            mutual = opened_me & i_opened
            my_nets_d = nets_to(acct, d)
            mutual_strangers = sorted(b for b in mutual if not (nets_to(b, d) & my_nets_d))
            n_ms = len(mutual_strangers)
            if n_ms >= 3:   # with only 2 partners, "they know each other" is too common among honest friends
                links = sum(1 for i in range(n_ms) for j in range(i + 1, n_ms)
                            if pair_known.get((mutual_strangers[i], mutual_strangers[j]), 1 << 30) <= d)
                closure = links / (n_ms * (n_ms - 1) / 2)
            else:
                closure = 0.0
            repeat = int(ho[ho.opener_acct.isin(mutual_strangers)].groupby("opener_acct").day.nunique().max()) if n_ms else 0
            # ---- v6 volume-free features
            partners = [b for b, k in partners_of.get(acct, []) if k <= d]
            my_ts = ts_ns[acct][day_of[acct] <= d]
            if partners and len(my_ts):
                near = np.zeros(len(my_ts), dtype=bool)
                for b in partners:
                    tb = ts_ns[b][day_of[b] <= d]
                    if not len(tb):
                        continue
                    i = np.searchsorted(tb, my_ts)
                    lo = np.abs(my_ts - tb[np.clip(i - 1, 0, len(tb) - 1)]); hi = np.abs(tb[np.clip(i, 0, len(tb) - 1)] - my_ts)
                    near |= np.minimum(lo, hi) <= win_ns
                cosession = float(near.mean())
            else:
                cosession = 0.0
            my_q = [(dd, m) for dd, m in quiz_masks.get(acct, ()) if dd <= d and m > 0]
            if my_q:
                pq = set().union(*[quiz_masks.get(b, set()) for b in partners]) if partners else set()
                quiz_twin = float(np.mean([(dd, m) in pq for dd, m in my_q]))
            else:
                quiz_twin = np.nan
            top_opener = float(ho.device_id.value_counts().head(2).sum() / len(ho)) if len(ho) >= 4 else np.nan
            dg = []
            for _, gd in h.groupby("day"):
                if len(gd) >= 2:
                    dg.extend(gd.ts.diff().dt.total_seconds().dropna().tolist())
            gap_cv_all = float(np.std(dg) / max(np.mean(dg), 1)) if len(dg) >= 3 else np.nan
            rows.append({
                "account_id": acct, "day": d,
                "account_age_days": d - g.day.min() + 1, "active_days": act_days,
                "actions_per_active_day": len(h) / act_days,
                "night_frac": float((h.hour < 6).mean()),
                "hour_entropy": _entropy(np.bincount(h.hour.astype(int), minlength=24).astype(float)),
                "gap_cv_mean": float(np.mean(gaps)) if gaps else np.nan,
                "n_devices": h.device_id.nunique(),
                "max_accts_per_device": int(df_.groupby("device_id").account_id.nunique().max()) if len(df_) else 1,
                "max_accts_per_net": int(nf_.groupby("net_id").account_id.nunique().max()) if len(nf_) else 1,
                "frac_net_datacenter": float(h.net_type.isin(["datacenter", "vpn"]).mean()),
                "frac_dev_emulator": float((h.dev_type == "emulator").mean()),
                "frac_dev_desktop": float((h.dev_type == "desktop").mean()),
                "share_frac": shares / len(h),
                "opens_per_share": len(ho) / shares if shares else np.nan,
                "frac_open_fast": float((ho.delay_s < 60).mean()) if len(ho) else np.nan,
                "mean_log_open_delay_s": float(np.log(ho.delay_s).mean()) if len(ho) else np.nan,
                "frac_open_same_net": float((ho.net_id == ho.share_net).mean()) if len(ho) else np.nan,
                "frac_open_datacenter": float((ho.open_net_type.isin(["datacenter", "vpn"]) | (ho.open_dev_type == "emulator")).mean()) if len(ho) else np.nan,
                "opener_diversity": ho.device_id.nunique() / len(ho) if len(ho) else np.nan,
                "frac_open_desktop": float((ho.open_dev_type == "desktop").mean()) if len(ho) else np.nan,
                "photo_near_dup_rate": float(pm.dup_near.mean()) if len(pm) else np.nan,
                "photo_exif_missing_rate": float(pm.exif_missing.mean()) if len(pm) else np.nan,
                "photo_mean_age_h": float(pm.photo_age_h.mean()) if pm.photo_age_h.notna().any() else np.nan,
                "quiz_mean_log_ms": float(np.log(qz.quiz_mean_ms).mean()) if len(qz) else np.nan,
                "quiz_cv": float((qz.quiz_sd_ms / qz.quiz_mean_ms).mean()) if len(qz) else np.nan,
                "frac_rule_failed": float(1 - h.rule_ok.mean()),
                "frac_open_by_user_device": float(ho.by_user_device.mean()) if len(ho) else np.nan,
                "reciprocity": len(mutual) / len(opened_me) if opened_me else 0.0,
                "reciprocity_strangers": len(mutual_strangers) / len(opened_me) if opened_me else 0.0,
                "out_opens_per_active_day": len(out_h) / act_days,
                "stranger_partners": n_ms, "circle_closure": closure, "partner_repeat_days": repeat,
                "closed_circle_partners": n_ms if len(ho) and ho.by_user_device.mean() >= CLOSED_CIRCLE_MIN_USER_OPENS else 0,
                "partner_cosession_frac": cosession, "quiz_twin_rate": quiz_twin,
                "top_opener_share": top_opener, "gap_cv_all": gap_cv_all,
                "day_rule_pay_rm": float(today.rule_pay_rm.sum()),
                "day_fraud_pay_rm": float(today.loc[today.is_fraud == 1, "rule_pay_rm"].sum()),
                "is_fraud": int(today.is_fraud.max()),
            })
    f = pd.DataFrame(rows)
    lab = accounts.set_index("account_id")
    f["label"] = f.account_id.map(lab.label)
    f["group"] = f.account_id.map(lab.group_id).fillna(f.account_id)
    return f
