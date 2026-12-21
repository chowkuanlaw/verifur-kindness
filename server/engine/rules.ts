// Rules-only verification. A line-by-line port of apply_rules() in verifur/features.py;
// tests/parity.test.ts checks it gives the same answers as the Python version.
import { ACTION_PRICE_RM, DAILY_CAP_RM, DAY_MS, type EngineData, type RuledAction } from "./types.js";

export const SHARE_MIN_OPENERS = 2;
export const QUIZ_MIN_MEAN_MS = 1000;
export const PHOTO_MAX_AGE_H = 24;
export const PET_MIN_PROB = 0.5;
export const NEAR_DUP_BITS = 3;
// A photo sent with the hash of its mirror image is also a near copy when either hash is within this many bits
// of an earlier photo. Measured on real PetFinder.my photos (realdata notebook, part B2): it catches 68% of
// edited copies, mirrored ones included, at the same 0.2% false-match rate as the plain 3-bit rule.
export const MIRROR_COPY_BITS = 9;
export const SHARE_OPEN_WINDOW_MS = 48 * 3_600_000;

const isNum = (x: unknown): x is number => typeof x === "number" && !Number.isNaN(x);

function popcount32(x: number): number {
  x = x - ((x >>> 1) & 0x55555555);
  x = (x & 0x33333333) + ((x >>> 2) & 0x33333333);
  return (((x + (x >>> 4)) & 0x0f0f0f0f) * 0x01010101) >>> 24;
}

/** Split a 16-hex-digit hash into two unsigned 32-bit halves. */
export function hashHalves(hex: string): [number, number] {
  const h = hex.padStart(16, "0");
  return [parseInt(h.slice(0, 8), 16) >>> 0, parseInt(h.slice(8), 16) >>> 0];
}

export function hammingHex(a: string, b: string): number {
  const [a1, a0] = hashHalves(a), [b1, b0] = hashHalves(b);
  return popcount32((a1 ^ b1) >>> 0) + popcount32((a0 ^ b0) >>> 0);
}

/** Stable sort by time (pandas sorts are effectively stable for our data; ties keep input order). */
export function byTime<T extends { ts: number }>(xs: T[]): T[] {
  return xs.map((x, i) => [x, i] as const).sort((p, q) => p[0].ts - q[0].ts || p[1] - q[1]).map((p) => p[0]);
}

/** For each pet moment: exact and near duplicate of an EARLIER photo by another account. */
export function photoDuplicateFlags(data: EngineData): Map<string, { exact: number; near: number }> {
  const pm = byTime(data.actions.filter((a) => a.action_type === "pet_moment" && a.photo_hash));
  const halves = pm.map((a) => hashHalves(a.photo_hash!));
  const mirrors = pm.map((a) => (a.photo_hash_mirror ? hashHalves(a.photo_hash_mirror) : null));
  const out = new Map<string, { exact: number; near: number }>();
  for (let i = 0; i < pm.length; i++) {
    let exact = 0, near = 0;
    const m = mirrors[i];
    for (let j = 0; j < i && !exact; j++) {
      if (pm[j].account_id === pm[i].account_id) continue;
      const d = popcount32((halves[i][0] ^ halves[j][0]) >>> 0) + popcount32((halves[i][1] ^ halves[j][1]) >>> 0);
      if (d === 0) exact = 1;
      if (d <= NEAR_DUP_BITS) near = 1;
      if (m && !near) {
        const dm = popcount32((m[0] ^ halves[j][0]) >>> 0) + popcount32((m[1] ^ halves[j][1]) >>> 0);
        if (Math.min(d, dm) <= MIRROR_COPY_BITS) near = 1;
      }
    }
    out.set(pm[i].action_id, { exact, near });
  }
  return out;
}

export function dayOf(ts: number, t0: number): number {
  return Math.floor((ts - t0) / DAY_MS);
}

/** Apply the verification rules, one quiz and one pet moment per day, and the RM3 daily cap. */
export function applyRules(data: EngineData, petMinProb: number = PET_MIN_PROB): RuledAction[] {
  const acts = byTime(data.actions);
  const ownDevices = new Map<string, Set<string>>();
  for (const a of acts) {
    if (!ownDevices.has(a.account_id)) ownDevices.set(a.account_id, new Set());
    ownDevices.get(a.account_id)!.add(a.device_id);
  }
  const shareById = new Map(acts.filter((a) => a.action_type === "share_pet").map((a) => [a.action_id, a]));
  const openers = new Map<string, Set<string>>();
  for (const o of data.opens) {
    const s = shareById.get(o.share_id);
    if (!s || o.ts > s.ts + SHARE_OPEN_WINDOW_MS) continue;
    if (ownDevices.get(s.account_id)?.has(o.device_id)) continue;
    if (!openers.has(o.share_id)) openers.set(o.share_id, new Set());
    openers.get(o.share_id)!.add(o.device_id);
  }
  const dups = photoDuplicateFlags(data);

  const seenKind = new Set<string>();
  const cum = new Map<string, number>();
  return acts.map((a) => {
    const day = dayOf(a.ts, data.t0);
    const nOpeners = openers.get(a.action_id)?.size ?? 0;
    const dup = dups.get(a.action_id) ?? { exact: 0, near: 0 };
    let ok = false;
    switch (a.action_type) {
      case "share_pet": ok = nOpeners >= SHARE_MIN_OPENERS; break;
      case "pet_moment":
        ok = isNum(a.pet_prob) && a.pet_prob >= petMinProb && dup.near !== 1 &&
          (!isNum(a.photo_age_h) || a.photo_age_h <= PHOTO_MAX_AGE_H);
        break;
      case "myth_quiz": ok = isNum(a.quiz_mean_ms) && a.quiz_mean_ms >= QUIZ_MIN_MEAN_MS; break;
      case "shelter_visit": ok = a.qr_ok === 1 && isNum(a.distance_km) && a.distance_km <= 1.0; break;
    }
    const kindKey = `${a.account_id}|${day}|${a.action_type}`;
    const firstOfKind = !seenKind.has(kindKey) || a.action_type === "share_pet" || a.action_type === "shelter_visit";
    seenKind.add(kindKey);
    const price = ACTION_PRICE_RM[a.action_type] * ((ok ? 1 : 0) * (firstOfKind ? 1 : 0));
    const dayKey = `${a.account_id}|${day}`;
    const c = (cum.get(dayKey) ?? 0) + price;
    cum.set(dayKey, c);
    const pay = Math.min(Math.max(DAILY_CAP_RM - (c - price), 0), price);
    return { ...a, day, n_openers: nOpeners, dup_exact: dup.exact, dup_near: dup.near,
             rule_ok: ok ? 1 : 0, price_rm: price, rule_pay_rm: pay };
  });
}
