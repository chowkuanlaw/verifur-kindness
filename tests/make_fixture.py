"""Builds tests/fixtures/*.json from the Python engine, so the TypeScript port can be checked against it.

    python tests/make_fixture.py <model.json> [n_honest] [days] [out]
"""
import json, sys, math
import numpy as np, pandas as pd
sys.path.insert(0, ".")
from verifur.simulator import SimConfig, simulate, stand_in_personas
from verifur.features import apply_rules, account_day_features, FEATURES
from verifur.model import score_exported, count_extreme

model_path = sys.argv[1]
n_honest = int(sys.argv[2]) if len(sys.argv) > 2 else 250
days = int(sys.argv[3]) if len(sys.argv) > 3 else 14
out = sys.argv[4] if len(sys.argv) > 4 else "tests/fixtures/parity_small.json"

cfg = SimConfig(n_honest=n_honest, days=days, seed=7)
# smaller attacks to keep the fixture small
for k, a in cfg.attacks.items():
    for key in ("n_accounts", "n_people", "n_rings", "n_farms"):
        if key in a:
            a[key] = max(1, a[key] // 4) if key != "n_rings" else 1
sim = simulate(stand_in_personas(n_honest * 2, seed=7), cfg)
acts = apply_rules(sim)
F = account_day_features(sim, acts)
model = json.load(open(model_path))
F["score"] = score_exported(model, F)
F["n_extreme"] = count_extreme(F, {k: tuple(v) for k, v in model["signal_limits"].items()})

ms = lambda s: (pd.to_datetime(s).astype("int64") // 10**6).tolist()
def clean(v):
    if v is None: return None
    if isinstance(v, (float, np.floating)):
        return None if math.isnan(v) else float(v)
    if isinstance(v, (np.integer,)): return int(v)
    return v

A = sim["actions"].copy()
A["ts"] = ms(A.ts)
A["photo_hash"] = [None if pd.isna(h) else format(int(h) & (2**64 - 1), "016x") for h in A.photo_hash]
O = sim["opens"].copy(); O["ts"] = ms(O.ts)
t0 = int(sim["actions"].ts.min().normalize().value // 10**6)
cols_a = ["action_id", "account_id", "ts", "action_type", "device_id", "net_id", "photo_hash", "photo_age_h",
          "exif_missing", "pet_prob", "quiz_mean_ms", "quiz_sd_ms", "qr_ok", "distance_km", "is_fraud"]
fixture = {
    "t0": t0,
    "actions": [{c: clean(r[c]) for c in cols_a} for r in A.to_dict("records")],
    "opens": [{c: clean(r[c]) for c in ["share_id", "ts", "device_id", "net_id"]} for r in O.to_dict("records")],
    "devices": dict(zip(sim["devices"].device_id, sim["devices"].device_type)),
    "nets": dict(zip(sim["networks"].net_id, sim["networks"].net_type)),
    "accounts": [{"account_id": r["account_id"], "label": r["label"], "group_id": clean(r["group_id"]),
                  "traits": r.get("traits", ""), "state": r.get("state")} for r in sim["accounts"].to_dict("records")],
    "expected_rules": {r["action_id"]: [int(r["rule_ok"]), float(r["rule_pay_rm"]), int(0 if pd.isna(r["dup_near"]) else r["dup_near"]), int(r["n_openers"])]
                       for r in acts.to_dict("records")},
    "expected_days": [{"account_id": r["account_id"], "day": int(r["day"]), "score": float(r["score"]),
                       "n_extreme": int(r["n_extreme"]), "features": {f: clean(r[f]) for f in FEATURES}}
                      for r in F.to_dict("records")],
}
json.dump(fixture, open(out, "w"))
print(f"{out}: {len(fixture['actions'])} actions, {len(fixture['opens'])} opens, {len(fixture['expected_days'])} account-days")
