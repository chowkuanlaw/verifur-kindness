// Two app changes backed by the real-data notebook: the mirror-aware duplicate-photo check and the long-wait boost.
import { test } from "node:test";
import assert from "node:assert/strict";
import { photoDuplicateFlags, MIRROR_COPY_BITS, NEAR_DUP_BITS } from "../server/engine/rules";
import type { EngineAction, EngineData, RuledAction } from "../server/engine/types";
import { payoutRows, type Loaded } from "../server/settle";
import { PET_BOOST } from "../server/petboost";

// Flip the lowest `n` bits of a 16-hex-digit hash.
const flip = (hex: string, n: number) => (BigInt("0x" + hex) ^ ((1n << BigInt(n)) - 1n)).toString(16).padStart(16, "0");
const H = "f0e1d2c3b4a59687";

function data(moments: Partial<EngineAction>[]): EngineData {
  return {
    t0: 0, opens: [], devices: new Map(), nets: new Map(),
    actions: moments.map((m, i) => ({ action_id: `a${i}`, account_id: `u${i}`, ts: 1000 * (i + 1), action_type: "pet_moment",
      device_id: `d${i}`, net_id: `n${i}`, ...m }) as EngineAction),
  };
}

test("plain hash: a copy within 3 bits is a near copy, 5 bits is not", () => {
  assert.equal(photoDuplicateFlags(data([{ photo_hash: H }, { photo_hash: flip(H, NEAR_DUP_BITS) }])).get("a1")!.near, 1);
  assert.equal(photoDuplicateFlags(data([{ photo_hash: H }, { photo_hash: flip(H, 5) }])).get("a1")!.near, 0);
});

test("with the mirror hash, a copy within 9 bits is caught, a mirrored copy too, a distant photo is not", () => {
  const other = "0123456789abcdef";
  const f = photoDuplicateFlags(data([
    { photo_hash: H },
    { photo_hash: flip(H, MIRROR_COPY_BITS), photo_hash_mirror: other },      // edited copy, 9 bits away
    { photo_hash: other, photo_hash_mirror: flip(H, 6) },                       // mirrored copy: its mirror matches
    { photo_hash: flip(H, 20), photo_hash_mirror: flip(other, 20) },            // a different photo
  ]));
  assert.equal(f.get("a1")!.near, 1);
  assert.equal(f.get("a2")!.near, 1);
  assert.equal(f.get("a3")!.near, 0);
});

test("the same account re-posting its own photo is not someone else's copy", () => {
  const d = data([{ photo_hash: H }, { photo_hash: flip(H, 2), photo_hash_mirror: H }]);
  d.actions[1].account_id = "u0";
  assert.equal(photoDuplicateFlags(d).get("a1")!.near, 0);
});

function loaded(acts: { id: string; type: RuledAction["action_type"]; pay: number; pet?: string; shelter: string }[]): Loaded {
  return {
    data: data([]),
    ruled: acts.map((a) => ({ action_id: a.id, account_id: "u", day: 0, action_type: a.type, rule_pay_rm: a.pay }) as unknown as RuledAction),
    actionShelter: new Map(acts.map((a) => [a.id, a.shelter])),
    accountShelter: new Map([["u", "s1"]]),
    actionPet: new Map(acts.map((a) => [a.id, a.pet ?? null])),
  };
}
const total = (rows: unknown[][]) => Math.round(rows.reduce((s, r) => s + (r[6] as number), 0) * 100) / 100;
const C = { id: "c" } as any;

test("long-wait boost: a share of a long-wait pet pays more, a likely-adopted pet less, other actions unchanged", () => {
  Object.assign(PET_BOOST, { slow: 1.5, fast: 0.6 });
  assert.equal(total(payoutRows(C, loaded([{ id: "x", type: "share_pet", pay: 0.3, pet: "slow", shelter: "s1" }]), "u", 0, 0.3)), 0.45);
  assert.equal(total(payoutRows(C, loaded([{ id: "x", type: "share_pet", pay: 0.3, pet: "fast", shelter: "s1" }]), "u", 0, 0.3)), 0.18);
  assert.equal(total(payoutRows(C, loaded([{ id: "x", type: "myth_quiz", pay: 0.2, shelter: "s1" }]), "u", 0, 0.2)), 0.2);
});

test("long-wait boost never takes a day past its cap, and money follows the boosted pet's shelter", () => {
  Object.assign(PET_BOOST, { slow: 2.0 });
  const L = loaded([{ id: "v", type: "shelter_visit", pay: 2.0, shelter: "s1" }, { id: "x", type: "share_pet", pay: 0.3, pet: "slow", shelter: "s2" },
                    { id: "y", type: "share_pet", pay: 0.3, pet: "slow", shelter: "s2" }, { id: "z", type: "pet_moment", pay: 0.4, shelter: "s1" }]);
  const rows = payoutRows(C, L, "u", 0, 3.0);
  assert.equal(total(rows), 3.0);
  const s2 = rows.filter((r) => r[2] === "s2").reduce((s, r) => s + (r[6] as number), 0);
  assert.ok(s2 > 3.0 * 0.6 / 3.0, "the boosted shares get a larger share of the day");
});

test("a pet that has already waited over 100 days counts as a long-stayer, whatever the model predicted", async () => {
  const { boostMultipliers, PET_RISK } = await import("../server/petboost");
  const m = boostMultipliers(PET_RISK);
  assert.ok(m.belang > 1.5, "Belang (14 months waiting) gets the largest boost");
  assert.equal(Math.max(...Object.values(m)), m.belang);
  const avg = Object.values(m).reduce((s, x) => s + x, 0) / Object.values(m).length;
  assert.ok(Math.abs(avg - 1) < 0.002, "the multipliers still average 1, so the sponsor's budget is unchanged");
  const noWait = boostMultipliers({ ...PET_RISK, belang: { risk: PET_RISK.belang.risk } });
  assert.equal(noWait.belang, 0.657, "without the wait, the model's own multiplier is kept (matches the notebook)");
});
