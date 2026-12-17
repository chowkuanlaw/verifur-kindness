// Account-day fraud features. A port of account_day_features() in verifur/features.py:
// cumulative to each day, with link opens known up to two days after it (the 48-hour hold).
import { byTime, dayOf } from "./rules.js";
import type { DeviceType, EngineData, NetType, RuledAction } from "./types.js";

export const FEATURES_BASE = [
  "account_age_days", "active_days", "actions_per_active_day", "night_frac", "hour_entropy", "gap_cv_mean",
  "n_devices", "max_accts_per_device", "max_accts_per_net", "frac_net_datacenter", "frac_dev_emulator",
  "frac_dev_desktop", "share_frac", "opens_per_share", "frac_open_fast", "mean_log_open_delay_s",
  "frac_open_same_net", "frac_open_datacenter", "opener_diversity", "frac_open_desktop",
  "photo_near_dup_rate", "photo_exif_missing_rate", "photo_mean_age_h", "quiz_mean_log_ms", "quiz_cv",
  "frac_rule_failed"] as const;
// Ring features: a closed group of strangers (no shared network) opening each other's links, day after day.
export const FEATURES_RING = ["stranger_partners", "circle_closure", "partner_repeat_days", "closed_circle_partners"] as const;
export const CLOSED_CIRCLE_MIN_USER_OPENS = 0.95;   // rings cannot get outsiders to open their links
export const FEATURES_GRAPH = ["frac_open_by_user_device", "reciprocity", "reciprocity_strangers",
  "out_opens_per_active_day", ...FEATURES_RING] as const;
export const FEATURES = [...FEATURES_BASE, ...FEATURES_GRAPH];

export interface AccountDay {
  account_id: string;
  day: number;
  features: Record<string, number>;   // NaN where a feature does not apply (e.g. no quizzes yet)
  day_rule_pay_rm: number;
  day_fraud_pay_rm: number;
  is_fraud: number;
}

const mean = (xs: number[]) => (xs.length ? xs.reduce((s, x) => s + x, 0) / xs.length : NaN);
const meanSkipNaN = (xs: (number | null | undefined)[]) =>
  mean(xs.filter((x): x is number => typeof x === "number" && !Number.isNaN(x)));
function sampleSd(xs: number[]): number {
  if (xs.length < 2) return NaN;
  const m = mean(xs);
  return Math.sqrt(xs.reduce((s, x) => s + (x - m) ** 2, 0) / (xs.length - 1));
}
function entropy(counts: number[]): number {
  const tot = counts.reduce((s, c) => s + c, 0);
  let e = 0;
  for (const c of counts) if (c > 0) { const p = c / tot; e -= p * Math.log(p); }
  return e;
}
const isBadNet = (t?: NetType) => t === "datacenter" || t === "vpn";

interface OpenRow {
  share_id: string; ts: number; device_id: string; net_id: string;
  account_id: string; share_net: string; day: number; delay_s: number;
  open_dev_type?: DeviceType; open_net_type?: NetType;
  opener_acct?: string; by_user_device: number; avail_day: number;
}

/**
 * Features for every (account, day with actions), or only for the account-days in `only`.
 * `acts` must come from applyRules() on the same data.
 */
export function accountDayFeatures(data: EngineData, acts: RuledAction[], only?: Set<string>): AccountDay[] {
  const { devices, nets, t0 } = data;
  const sorted = byTime(acts);

  // device / network -> account -> first day seen; first account to use each device
  const devFirst = new Map<string, Map<string, number>>();
  const netFirst = new Map<string, Map<string, number>>();
  const devOwner = new Map<string, string>();
  for (const a of sorted) {
    if (!devFirst.has(a.device_id)) devFirst.set(a.device_id, new Map());
    const dm = devFirst.get(a.device_id)!;
    dm.set(a.account_id, Math.min(dm.get(a.account_id) ?? Infinity, a.day));
    if (!netFirst.has(a.net_id)) netFirst.set(a.net_id, new Map());
    const nm = netFirst.get(a.net_id)!;
    nm.set(a.account_id, Math.min(nm.get(a.account_id) ?? Infinity, a.day));
    if (!devOwner.has(a.device_id)) devOwner.set(a.device_id, a.account_id);
  }
  const acctNets = new Map<string, [string, number][]>();
  for (const [n, m] of netFirst) for (const [acc, d] of m) {
    if (!acctNets.has(acc)) acctNets.set(acc, []);
    acctNets.get(acc)!.push([n, d]);
  }
  const netsTo = (acc: string, d: number) => new Set((acctNets.get(acc) ?? []).filter(([, dd]) => dd <= d).map(([n]) => n));

  const shareById = new Map(acts.map((a) => [a.action_id, a]));
  const openRows: OpenRow[] = [];
  for (const o of data.opens) {
    const s = shareById.get(o.share_id);
    if (!s) continue;
    const opener = devOwner.get(o.device_id);
    openRows.push({
      ...o, account_id: s.account_id, share_net: s.net_id, day: s.day,
      delay_s: Math.max((o.ts - s.ts) / 1000, 1),
      open_dev_type: devices.get(o.device_id), open_net_type: nets.get(o.net_id),
      opener_acct: opener, by_user_device: opener !== undefined && opener !== s.account_id ? 1 : 0,
      avail_day: dayOf(o.ts, t0),
    });
  }
  const bySharer = new Map<string, OpenRow[]>();
  const byOpener = new Map<string, OpenRow[]>();
  for (const o of openRows) {
    if (!bySharer.has(o.account_id)) bySharer.set(o.account_id, []);
    bySharer.get(o.account_id)!.push(o);
    if (o.opener_acct !== undefined && o.opener_acct !== o.account_id) {
      if (!byOpener.has(o.opener_acct)) byOpener.set(o.opener_acct, []);
      byOpener.get(o.opener_acct)!.push(o);
    }
  }

  // Who-opens-whom between accounts, with the first day each pair is known (share day <= d, open known by d + 2).
  const pairKnown = new Map<string, number>();
  for (const o of openRows) {
    if (o.opener_acct === undefined || o.opener_acct === o.account_id) continue;
    const [x, y] = o.opener_acct < o.account_id ? [o.opener_acct, o.account_id] : [o.account_id, o.opener_acct];
    const key = `${x}\u0000${y}`;
    const k = Math.max(o.day, o.avail_day - 2);
    if (k < (pairKnown.get(key) ?? Infinity)) pairKnown.set(key, k);
  }

  const byAcct = new Map<string, RuledAction[]>();
  for (const a of sorted) {
    if (!byAcct.has(a.account_id)) byAcct.set(a.account_id, []);
    byAcct.get(a.account_id)!.push(a);
  }

  const rows: AccountDay[] = [];
  for (const [acct, g] of byAcct) {
    const go = bySharer.get(acct) ?? [];
    const outgoing = byOpener.get(acct) ?? [];
    const myDevs = new Set(g.map((a) => a.device_id));
    const myNets = new Set(g.map((a) => a.net_id));
    const firstDay = Math.min(...g.map((a) => a.day));
    const days = [...new Set(g.map((a) => a.day))].sort((x, y) => x - y);
    for (const d of days) {
      if (only && !only.has(`${acct}|${d}`)) continue;
      const h = g.filter((a) => a.day <= d);
      const actDays = new Set(h.map((a) => a.day)).size;
      const today = h.filter((a) => a.day === d);

      const gaps: number[] = [];
      const perDay = new Map<number, RuledAction[]>();
      for (const a of h) { if (!perDay.has(a.day)) perDay.set(a.day, []); perDay.get(a.day)!.push(a); }
      for (const [, gd] of [...perDay].sort((x, y) => x[0] - y[0])) {
        if (gd.length >= 3) {
          const s = gd.slice(1).map((a, i) => (a.ts - gd[i].ts) / 1000);
          gaps.push(sampleSd(s) / Math.max(mean(s), 1));
        }
      }

      const maxAccts = (first: Map<string, Map<string, number>>, keys: Set<string>) => {
        let mx = 0;
        for (const k of keys) {
          const m = first.get(k);
          if (!m) continue;
          let n = 0;
          for (const dd of m.values()) if (dd <= d) n++;
          mx = Math.max(mx, n);
        }
        return mx || 1;
      };

      const ho = go.filter((o) => o.day <= d && o.avail_day <= d + 2);
      const shares = h.filter((a) => a.action_type === "share_pet").length;
      const pm = h.filter((a) => a.action_type === "pet_moment");
      const qz = h.filter((a) => a.action_type === "myth_quiz");
      const openedMe = new Set(ho.map((o) => o.opener_acct).filter((x): x is string => x !== undefined));
      openedMe.delete(acct);
      const outH = outgoing.filter((o) => o.avail_day <= d + 2 && o.day <= d);
      const iOpened = new Set(outH.map((o) => o.account_id));
      const mutual = [...openedMe].filter((b) => iOpened.has(b));
      const myNetsD = netsTo(acct, d);
      const mutualStrangers = mutual.filter((b) => ![...netsTo(b, d)].some((n) => myNetsD.has(n)))
        .sort((x, y) => (x < y ? -1 : x > y ? 1 : 0));
      const nMs = mutualStrangers.length;
      let closure = 0;
      if (nMs >= 3) {   // with only 2 partners, "they know each other" is too common among honest friends
        let links = 0;
        for (let i = 0; i < nMs; i++) for (let j = i + 1; j < nMs; j++)
          if ((pairKnown.get(`${mutualStrangers[i]}\u0000${mutualStrangers[j]}`) ?? Infinity) <= d) links++;
        closure = links / ((nMs * (nMs - 1)) / 2);
      }
      const msSet = new Set(mutualStrangers);
      const partnerDays = new Map<string, Set<number>>();
      for (const o of ho) if (o.opener_acct !== undefined && msSet.has(o.opener_acct)) {
        if (!partnerDays.has(o.opener_acct)) partnerDays.set(o.opener_acct, new Set());
        partnerDays.get(o.opener_acct)!.add(o.day);
      }
      const repeat = Math.max(0, ...[...partnerDays.values()].map((x) => x.size));
      const userOpenShare = ho.length ? mean(ho.map((o) => o.by_user_device)) : NaN;
      const hourCounts = new Array(24).fill(0);
      for (const a of h) hourCounts[new Date(a.ts).getUTCHours()]++;
      const frac = (xs: unknown[], pred: (x: any) => boolean) => (xs.length ? xs.filter(pred).length / xs.length : NaN);

      const f: Record<string, number> = {
        account_age_days: d - firstDay + 1,
        active_days: actDays,
        actions_per_active_day: h.length / actDays,
        night_frac: frac(h, (a: RuledAction) => new Date(a.ts).getUTCHours() < 6),
        hour_entropy: entropy(hourCounts),
        gap_cv_mean: gaps.length ? mean(gaps) : NaN,
        n_devices: new Set(h.map((a) => a.device_id)).size,
        max_accts_per_device: maxAccts(devFirst, myDevs),
        max_accts_per_net: maxAccts(netFirst, myNets),
        frac_net_datacenter: frac(h, (a: RuledAction) => isBadNet(nets.get(a.net_id))),
        frac_dev_emulator: frac(h, (a: RuledAction) => devices.get(a.device_id) === "emulator"),
        frac_dev_desktop: frac(h, (a: RuledAction) => devices.get(a.device_id) === "desktop"),
        share_frac: shares / h.length,
        opens_per_share: shares ? ho.length / shares : NaN,
        frac_open_fast: frac(ho, (o: OpenRow) => o.delay_s < 60),
        mean_log_open_delay_s: ho.length ? mean(ho.map((o) => Math.log(o.delay_s))) : NaN,
        frac_open_same_net: frac(ho, (o: OpenRow) => o.net_id === o.share_net),
        frac_open_datacenter: frac(ho, (o: OpenRow) => isBadNet(o.open_net_type) || o.open_dev_type === "emulator"),
        opener_diversity: ho.length ? new Set(ho.map((o) => o.device_id)).size / ho.length : NaN,
        frac_open_desktop: frac(ho, (o: OpenRow) => o.open_dev_type === "desktop"),
        photo_near_dup_rate: pm.length ? mean(pm.map((a) => a.dup_near)) : NaN,
        photo_exif_missing_rate: pm.length ? meanSkipNaN(pm.map((a) => a.exif_missing)) : NaN,
        photo_mean_age_h: meanSkipNaN(pm.map((a) => a.photo_age_h)),
        quiz_mean_log_ms: qz.length ? meanSkipNaN(qz.map((a) => (a.quiz_mean_ms ? Math.log(a.quiz_mean_ms) : NaN))) : NaN,
        quiz_cv: qz.length ? meanSkipNaN(qz.map((a) => (a.quiz_sd_ms ?? NaN) / (a.quiz_mean_ms ?? NaN))) : NaN,
        frac_rule_failed: 1 - mean(h.map((a) => a.rule_ok)),
        frac_open_by_user_device: userOpenShare,
        reciprocity: openedMe.size ? mutual.length / openedMe.size : 0,
        reciprocity_strangers: openedMe.size ? mutualStrangers.length / openedMe.size : 0,
        out_opens_per_active_day: outH.length / actDays,
        stranger_partners: nMs,
        circle_closure: closure,
        partner_repeat_days: repeat,
        closed_circle_partners: ho.length && userOpenShare >= CLOSED_CIRCLE_MIN_USER_OPENS ? nMs : 0,
      };
      rows.push({
        account_id: acct, day: d, features: f,
        day_rule_pay_rm: today.reduce((s, a) => s + a.rule_pay_rm, 0),
        day_fraud_pay_rm: today.filter((a) => a.is_fraud === 1).reduce((s, a) => s + a.rule_pay_rm, 0),
        is_fraud: Math.max(0, ...today.map((a) => a.is_fraud ?? 0)),
      });
    }
  }
  return rows;
}
