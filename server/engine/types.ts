// Shared shapes for the verification engine. Times are "Malaysia clock" milliseconds:
// UTC milliseconds + 8 hours, so getUTCHours() gives the local hour the person saw.

export type ActionType = "share_pet" | "pet_moment" | "myth_quiz" | "shelter_visit";
export type DeviceType = "android" | "ios" | "desktop" | "emulator";
export type NetType = "residential" | "mobile" | "office" | "vpn" | "datacenter";

export interface EngineAction {
  action_id: string;
  account_id: string;
  ts: number;
  action_type: ActionType;
  device_id: string;
  net_id: string;
  photo_hash?: string | null;     // 64-bit perceptual hash as 16 hex characters
  photo_hash_mirror?: string | null; // the same hash of the mirrored photo (live app only)
  photo_embed?: string | null;     // image features, base64 int8 (see shared/photomatch.ts)
  photo_embed_mirror?: string | null;
  photo_age_h?: number | null;
  exif_missing?: number | null;
  pet_prob?: number | null;
  quiz_mean_ms?: number | null;
  quiz_sd_ms?: number | null;
  qr_ok?: number | null;
  distance_km?: number | null;
  is_fraud?: number;              // only known for simulated (seed) data
}

export interface EngineOpen { share_id: string; ts: number; device_id: string; net_id: string }

export interface EngineData {
  actions: EngineAction[];
  opens: EngineOpen[];
  devices: Map<string, DeviceType>;
  nets: Map<string, NetType>;
  t0: number;                     // Malaysia-clock midnight of day 0 (challenge start)
}

export interface RuledAction extends EngineAction {
  day: number;
  n_openers: number;
  dup_exact: number;
  dup_near: number;
  rule_ok: number;
  price_rm: number;
  rule_pay_rm: number;
}

export const ACTION_PRICE_RM: Record<ActionType, number> = {
  share_pet: 0.3, pet_moment: 0.5, myth_quiz: 0.2, shelter_visit: 2.0,
};
export const DAILY_CAP_RM = 3.0;
export const DAY_MS = 86_400_000;
export const MYT_OFFSET_MS = 8 * 3_600_000;
