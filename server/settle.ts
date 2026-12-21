// Loads a challenge's activity, runs the rules and the fraud model, and settles account-days.
// Every account-day is decided 48 hours after it ends (Malaysia time), exactly as validated in the notebook.
import { batchInsert, one, q } from "./db.js";
import { PETCHECK_THRESHOLD } from "./engine/petcheck.js";
import { HttpError } from "./http.js";
import { newId } from "./identity.js";
import { applyRules } from "./engine/rules.js";
import { accountDayFeatures } from "./engine/features.js";
import { decide, extremeSignals, parseModel, score, type FraudModel } from "./engine/scorer.js";
import { DAILY_CAP_RM, DAY_MS, MYT_OFFSET_MS, type EngineData, type RuledAction } from "./engine/types.js";
import { petBoost } from "./petboost.js";
import { photoMatches } from "./engine/photomatch.js";
import { MODEL_TEXT } from "./model/model.js";

let model: FraudModel | null = null;
export function getModel(): FraudModel {
  if (!model) model = parseModel(MODEL_TEXT);
  return model;
}

export const mytMs = (d: Date | string | number) => new Date(d).getTime() + MYT_OFFSET_MS;
export const fromMytMs = (ms: number) => new Date(ms - MYT_OFFSET_MS);

export interface Challenge { id: string; name: string; sponsor_name: string; sponsor_blurb: string; budget_rm: number; start_date: string; end_date: string }

export async function getChallenge(id?: string): Promise<Challenge> {
  const c = id ? await one<any>(`select * from challenges where id = $1`, [id])
               : await one<any>(`select * from challenges order by start_date desc limit 1`);
  if (!c) throw new HttpError(503, "No challenge found. Load the demo data first.");
  const date = (d: any) => (d instanceof Date ? d.toISOString().slice(0, 10) : String(d).slice(0, 10));
  return { ...c, budget_rm: Number(c.budget_rm), start_date: date(c.start_date), end_date: date(c.end_date) };
}

/** Malaysia-clock midnight of the challenge's first day. */
export const challengeT0 = (c: Challenge) => Date.parse(`${c.start_date}T00:00:00Z`);
export const dayIndex = (c: Challenge, now = Date.now()) => Math.floor((mytMs(now) - challengeT0(c)) / DAY_MS);
export const dayDate = (c: Challenge, day: number) => new Date(challengeT0(c) + day * DAY_MS).toISOString().slice(0, 10);

export interface Loaded {
  data: EngineData; ruled: RuledAction[]; actionShelter: Map<string, string | null>; accountShelter: Map<string, string | null>;
  actionPet: Map<string, string | null>;
}

let cache: { key: string; at: number; value: Loaded } | null = null;

export async function loadChallenge(c: Challenge, maxAgeMs = 0): Promise<Loaded> {
  if (cache && cache.key === c.id && Date.now() - cache.at < maxAgeMs) return cache.value;
  const acts = await q<any>(`select a.*, ac.shelter_id as account_shelter from actions a join accounts ac on ac.id = a.account_id
                             where a.challenge_id = $1`, [c.id]);
  const opens = await q<any>(`select o.share_id, o.ts, o.device_id, o.net_id from opens o join actions a on a.id = o.share_id
                              where a.challenge_id = $1`, [c.id]);
  const devs = await q<any>(`select id, device_type from devices where id in (
                               select device_id from actions where challenge_id = $1
                               union select o.device_id from opens o join actions a on a.id = o.share_id where a.challenge_id = $1)`, [c.id]);
  const nets = await q<any>(`select id, net_type from networks where id in (
                               select net_id from actions where challenge_id = $1
                               union select o.net_id from opens o join actions a on a.id = o.share_id where a.challenge_id = $1)`, [c.id]);
  const num = (x: any) => (x === null || x === undefined ? null : Number(x));
  const data: EngineData = {
    t0: challengeT0(c),
    actions: acts.map((a) => ({
      action_id: a.id, account_id: a.account_id, ts: mytMs(a.ts), action_type: a.action_type,
      device_id: a.device_id, net_id: a.net_id, photo_hash: a.photo_hash, photo_hash_mirror: a.photo_hash_mirror ?? null,
      photo_embed: a.photo_embed ?? null, photo_embed_mirror: a.photo_embed_mirror ?? null,
      photo_age_h: num(a.photo_age_h),
      exif_missing: num(a.exif_missing), pet_prob: num(a.pet_prob), quiz_mean_ms: num(a.quiz_mean_ms),
      quiz_sd_ms: num(a.quiz_sd_ms), qr_ok: num(a.qr_ok), distance_km: num(a.distance_km),
      is_fraud: a.is_fraud === null ? undefined : Number(a.is_fraud),
    })),
    opens: opens.map((o) => ({ share_id: o.share_id, ts: mytMs(o.ts), device_id: o.device_id, net_id: o.net_id })),
    devices: new Map(devs.map((d) => [d.id, d.device_type])),
    nets: new Map(nets.map((n) => [n.id, n.net_type])),
  };
  const value: Loaded = {
    data, ruled: applyRules(data, PETCHECK_THRESHOLD),
    actionShelter: new Map(acts.map((a) => [a.id, a.shelter_id ?? a.account_shelter ?? null])),
    accountShelter: new Map(acts.map((a) => [a.account_id, a.account_shelter ?? null])),
    actionPet: new Map(acts.map((a) => [a.id, a.pet_id ?? null])),
  };
  cache = { key: c.id, at: Date.now(), value };
  return value;
}
export const invalidateCache = () => { cache = null; };

export interface SettleResult { settled: number; paid: number; held: number; rejected: number; paid_rm: number; due_up_to_day: number }

/**
 * Settle every account-day that is due and not settled yet.
 * `demoNow` settles up to and including today (for the demo only: opens arriving later are not counted).
 */
export async function settle(c: Challenge, opts: { now?: number; demoNow?: boolean } = {}): Promise<SettleResult> {
  const today = dayIndex(c, opts.now ?? Date.now());
  const dueMax = opts.demoNow ? today : today - 3;      // day d is due once day d+2 has ended
  invalidateCache();
  const L = await loadChallenge(c);
  const done = new Set((await q<any>(`select account_id, day from settlements where challenge_id = $1`, [c.id]))
    .map((s) => `${s.account_id}|${s.day}`));
  const due = new Set<string>();
  for (const a of L.ruled) if (a.day <= dueMax && a.day >= 0 && !done.has(`${a.account_id}|${a.day}`)) due.add(`${a.account_id}|${a.day}`);
  const res: SettleResult = { settled: 0, paid: 0, held: 0, rejected: 0, paid_rm: 0, due_up_to_day: dueMax };
  if (!due.size) return res;

  const m = getModel();
  const rows = accountDayFeatures(L.data, L.ruled, due).sort((x, y) => x.day - y.day);
  // Photo match: a paid pet moment that looks like another account's recent photo sends the day to review.
  const toCheck = new Set(L.ruled.filter((a) => a.action_type === "pet_moment" && a.rule_pay_rm > 0 && due.has(`${a.account_id}|${a.day}`))
    .map((a) => a.action_id));
  const matched = photoMatches(L.data.actions.filter((a) => a.action_type === "pet_moment"), toCheck);
  const matchedDays = new Set(L.ruled.filter((a) => matched.has(a.action_id)).map((a) => `${a.account_id}|${a.day}`));
  let remaining = c.budget_rm - Number((await one<any>(`select coalesce(sum(amount_rm), 0) as s from ledger where challenge_id = $1`, [c.id]))!.s);
  const setRows: unknown[][] = [], ledRows: unknown[][] = [];
  for (const r of rows) {
    const s = score(m, r.features);
    const sig = extremeSignals(m, r.features);
    let decision = decide(m, s, sig.length);
    if (matchedDays.has(`${r.account_id}|${r.day}`)) {
      sig.push("photo_match_review");
      if (decision === "pay") decision = "hold";   // review, never reject on a photo match alone
    }
    const amount = Math.round(r.day_rule_pay_rm * 100) / 100;
    // A day worth RM0 (nothing passed the basic checks) needs no payment and no review.
    const status = amount === 0 ? "none" : decision === "pay" ? "paid" : decision === "hold" ? "held" : "rejected";
    setRows.push([c.id, r.account_id, r.day, s, JSON.stringify(sig), amount, decision, status]);
    res.settled++;
    res[decision === "pay" ? "paid" : decision === "hold" ? "held" : "rejected"]++;
    if (status === "paid" && amount > 0 && remaining > 0) {
      const led = payoutRows(c, L, r.account_id, r.day, Math.min(amount, remaining), Math.min(DAILY_CAP_RM, remaining));
      const paid = led.reduce((x, l) => x + (l[6] as number), 0);
      ledRows.push(...led); remaining -= paid; res.paid_rm += paid;
    }
  }
  await batchInsert("settlements", ["challenge_id", "account_id", "day", "score", "signals", "amount_rm", "decision", "status"], setRows);
  await batchInsert("ledger", ["id", "challenge_id", "shelter_id", "account_id", "day", "kind", "amount_rm"], ledRows);
  res.paid_rm = Math.round(res.paid_rm * 100) / 100;
  return res;
}

/** Ledger rows paying an account-day to the shelters its paid actions supported, in proportion.
 *  Shares of a pet likely to wait long count for more (the long-wait boost, see petboost.ts), within the daily cap. */
export function payoutRows(c: Challenge, L: Loaded, accountId: string, day: number, amount: number, cap = DAILY_CAP_RM): unknown[][] {
  const paidActs = L.ruled.filter((a) => a.account_id === accountId && a.day === day && a.rule_pay_rm > 0);
  const total = paidActs.reduce((s, a) => s + a.rule_pay_rm, 0);
  if (!total) return [];
  const value = (a: RuledAction) => a.rule_pay_rm * (a.action_type === "share_pet" ? petBoost(L.actionPet?.get(a.action_id)) : 1);
  const boosted = paidActs.reduce((s, a) => s + value(a), 0);
  const payable = Math.min(amount * boosted / total, Math.max(cap, amount));
  const byShelter = new Map<string, number>();
  for (const a of paidActs) {
    const sh = L.actionShelter.get(a.action_id) ?? L.accountShelter.get(accountId) ?? "bukit-ekor";
    byShelter.set(sh, (byShelter.get(sh) ?? 0) + value(a));
  }
  const rows: unknown[][] = [];
  for (const [sh, v] of byShelter) {
    const amt = Math.round((payable * v) / boosted * 100) / 100;
    if (amt > 0) rows.push([newId("led"), c.id, sh, accountId, day, "verified_payout", amt]);
  }
  return rows;
}

export async function payout(c: Challenge, L: Loaded, accountId: string, day: number, amount: number): Promise<number> {
  const rows = payoutRows(c, L, accountId, day, amount);
  await batchInsert("ledger", ["id", "challenge_id", "shelter_id", "account_id", "day", "kind", "amount_rm"], rows);
  return Math.round(rows.reduce((x, r) => x + (r[6] as number), 0) * 100) / 100;
}
