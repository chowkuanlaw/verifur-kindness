// Checks the TypeScript engine against the Python engine on the same simulated data.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { applyRules } from "../server/engine/rules";
import { accountDayFeatures, FEATURES } from "../server/engine/features";
import { parseModel, score, extremeSignals } from "../server/engine/scorer";
import type { EngineData } from "../server/engine/types";

const fx = JSON.parse(readFileSync("tests/fixtures/parity_small.json", "utf8"));
// A model trained on the current feature set, so every feature (including new ones) is checked.
const model = parseModel(readFileSync("tests/fixtures/parity_model.json", "utf8"));
const data: EngineData = {
  actions: fx.actions, opens: fx.opens, t0: fx.t0,
  devices: new Map(Object.entries(fx.devices)) as EngineData["devices"],
  nets: new Map(Object.entries(fx.nets)) as EngineData["nets"],
};
const close = (a: number | null, b: number, tol = 1e-9) =>
  (a === null && Number.isNaN(b)) || (a !== null && Math.abs(a - b) <= tol * Math.max(1, Math.abs(a)));

const ruled = applyRules(data);

test("rules match Python for every action", () => {
  let bad = 0;
  for (const a of ruled) {
    const [ok, pay, near, nOpen] = fx.expected_rules[a.action_id];
    if (ok !== a.rule_ok || !close(pay, a.rule_pay_rm) || near !== a.dup_near || nOpen !== a.n_openers) {
      if (bad++ < 5) console.log("rule mismatch", a.action_id, a.action_type, { ok, pay, near, nOpen }, a.rule_ok, a.rule_pay_rm, a.dup_near, a.n_openers);
    }
  }
  assert.equal(bad, 0);
});

test("features, scores and extreme signals match Python for every account-day", () => {
  const ts = accountDayFeatures(data, ruled);
  const byKey = new Map(ts.map((r) => [`${r.account_id}|${r.day}`, r]));
  assert.equal(ts.length, fx.expected_days.length);
  let badF = 0, badS = 0, badX = 0, maxDiff = 0;
  for (const e of fx.expected_days) {
    const r = byKey.get(`${e.account_id}|${e.day}`)!;
    assert.ok(r, `missing ${e.account_id} day ${e.day}`);
    for (const f of FEATURES) {
      // The fixture stores times in milliseconds while Python keeps nanoseconds, so timing features differ at ~1e-6.
      if (!close(e.features[f], r.features[f], f === "mean_log_open_delay_s" ? 1e-3 : 1e-5)) {
        if (badF++ < 8) console.log("feature mismatch", e.account_id, e.day, f, e.features[f], r.features[f]);
      }
    }
    const s = score(model, r.features);
    maxDiff = Math.max(maxDiff, Math.abs(s - e.score));
    if (Math.abs(s - e.score) > 1e-6) badS++;
    if (extremeSignals(model, r.features).length !== e.n_extreme) badX++;
  }
  console.log(`account-days ${ts.length}, max score difference ${maxDiff.toExponential(2)}`);
  assert.equal(badF, 0, "feature mismatches");
  assert.equal(badS, 0, "score mismatches");
  assert.equal(badX, 0, "extreme-signal mismatches");
});
