// Scores account-days with the boosted-trees model exported by the Kaggle notebook
// (verifur_fraud_model.json), plus the extreme-signal layer, and decides pay / hold / reject.

export interface Tree { f: number[]; t: number[]; m: number[]; l: number[]; r: number[]; leaf: number[]; v: number[] }
export type SignalRule = "above" | "at_or_above" | "below" | "at_or_below" | "off" | "high" | "low";
export interface FraudModel {
  type: string;
  features: string[];
  baseline: number;
  trees: Tree[];
  signal_limits: Record<string, [SignalRule, number | null]>;
  thresholds: { hold: number; reject: number };
  validation?: Record<string, Record<string, number>>;
}

/** Python's json.dump writes Infinity/NaN, which JSON.parse rejects. */
export function parseModel(text: string): FraudModel {
  const fixed = text.replace(/-Infinity\b/g, "-1e308").replace(/\bInfinity\b/g, "1e308").replace(/\bNaN\b/g, "null");
  return JSON.parse(fixed) as FraudModel;
}

export function score(model: FraudModel, feats: Record<string, number>): number {
  const x = model.features.map((f) => feats[f]);
  let raw = model.baseline;
  for (const t of model.trees) {
    let n = 0;
    while (!t.leaf[n]) {
      const v = x[t.f[n]];
      const goLeft = v === undefined || v === null || Number.isNaN(v) ? t.m[n] === 1 : v <= t.t[n];
      n = goLeft ? t.l[n] : t.r[n];
    }
    raw += t.v[n];
  }
  return 1 / (1 + Math.exp(-raw));
}

const CMP: Record<string, (x: number, v: number) => boolean> = {
  above: (x, v) => x > v, high: (x, v) => x > v, at_or_above: (x, v) => x >= v,
  below: (x, v) => x < v, low: (x, v) => x < v, at_or_below: (x, v) => x <= v,
};

/** Which signals are beyond what 99.5% of honest account-days show. */
export function extremeSignals(model: FraudModel, feats: Record<string, number>): string[] {
  const out: string[] = [];
  for (const [f, [rule, v]] of Object.entries(model.signal_limits)) {
    if (rule === "off" || v === null) continue;
    const x = feats[f];
    if (x === undefined || Number.isNaN(x)) continue;
    if (CMP[rule](x, v)) out.push(f);
  }
  return out;
}

export type Decision = "pay" | "hold" | "reject";
export const HOLD_SIGNALS = 2, REJECT_SIGNALS = 3;

export function decide(model: FraudModel, s: number, nExtreme: number): Decision {
  if (s >= model.thresholds.reject || nExtreme >= REJECT_SIGNALS) return "reject";
  if (s >= model.thresholds.hold || nExtreme >= HOLD_SIGNALS) return "hold";
  return "pay";
}

/** Plain-language reasons for a hold or reject, for the person and the reviewer. */
export const SIGNAL_TEXT: Record<string, string> = {
  night_frac: "most activity in the middle of the night",
  frac_net_datacenter: "acting from a hosting or VPN network",
  frac_dev_emulator: "using a phone emulator",
  max_accts_per_device: "several accounts on the same device",
  max_accts_per_net: "many accounts on the same network",
  frac_open_fast: "links opened within seconds of sharing",
  frac_open_same_net: "links opened from the sharer's own network",
  frac_open_datacenter: "links opened from hosting networks or emulators",
  frac_open_desktop: "links opened mostly from desktop browsers",
  photo_near_dup_rate: "photos matching someone else's earlier photo",
  photo_exif_missing_rate: "photos without camera information",
  frac_rule_failed: "many actions failing the basic checks",
  frac_open_by_user_device: "links opened mostly by other VeriFur users",
  reciprocity: "a group of accounts opening each other's links",
  reciprocity_strangers: "accounts with no shared network opening each other's links",
  out_opens_per_active_day: "opening many other people's links",
  stranger_partners: "many people on other networks swapping link opens with this account",
  circle_closure: "a tight circle whose members all open each other's links",
  partner_repeat_days: "the same people opening this account's links day after day",
  closed_circle_partners: "links opened only by a circle of other participants, never by outside friends",
  actions_per_active_day: "unusually many actions a day",
  opens_per_share: "unusually many opens per share",
  gap_cv_mean: "actions at machine-regular intervals",
  opener_diversity: "the same few devices opening every link",
  quiz_mean_log_ms: "quiz answered faster than a person can read",
  quiz_cv: "quiz answers all taking exactly the same time",
  mean_log_open_delay_s: "links opened unusually soon after sharing",
  photo_match_review: "a photo that looks like someone else's recent photo (a person checks it)",
};
