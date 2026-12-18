// Who is acting, from which device and which network. These feed the fraud features.
import { createHash, createHmac, randomBytes, timingSafeEqual } from "node:crypto";
import { q } from "./db.js";
import { clientIp, cookies, setCookie, type Req } from "./http.js";
import type { DeviceType, NetType } from "./engine/types.js";

const DEV_SECRET = "verifur-dev-secret-change-me";
export function secret(): string {
  const s = process.env.SESSION_SECRET;
  if (!s && process.env.VERCEL_ENV === "production") throw new Error("SESSION_SECRET must be set in production");
  return s ?? DEV_SECRET;
}
export const isDemoMode = () => process.env.DEMO_MODE !== "0";
export const adminKey = () => process.env.ADMIN_KEY ?? (process.env.VERCEL_ENV === "production" ? "" : "demo-admin");
/** Private key for wiping and reloading the demo. Unset means wiping is switched off. The reviewer key is public
 *  for judges, so it can review and settle the simulated money but never erase the demo. */
export const ownerKey = () => process.env.OWNER_KEY ?? "";

export const newId = (prefix: string) => `${prefix}_${randomBytes(9).toString("base64url")}`;
export const sha = (s: string) => createHash("sha256").update(s).digest("hex");
export const hmac = (key: string, s: string) => createHmac("sha256", key).update(s).digest("base64url");

// ---------------------------------------------------------------- sessions
const SESSION_DAYS = 30;
export function sessionCookie(accountId: string): string {
  const exp = Date.now() + SESSION_DAYS * 86_400_000;
  const payload = `${accountId}.${exp}`;
  return setCookie("vf_sess", `${payload}.${hmac(secret(), payload)}`, SESSION_DAYS * 86_400);
}
export const clearSessionCookie = () => setCookie("vf_sess", "", 0);

export function sessionAccount(req: Req): string | null {
  const raw = cookies(req).vf_sess;
  if (!raw) return null;
  const i = raw.lastIndexOf(".");
  const payload = raw.slice(0, i), sig = raw.slice(i + 1);
  const good = hmac(secret(), payload);
  if (sig.length !== good.length || !timingSafeEqual(Buffer.from(sig), Buffer.from(good))) return null;
  const [acct, exp] = payload.split(".");
  return Number(exp) > Date.now() ? acct : null;
}

// ---------------------------------------------------------------- devices
export interface DeviceHints { device_id?: string; webdriver?: boolean; renderer?: string; touch?: boolean }

export function deviceType(ua: string, hints: DeviceHints = {}): DeviceType {
  const r = hints.renderer ?? "";
  if (hints.webdriver || /HeadlessChrome|PhantomJS|Puppeteer|Playwright/i.test(ua) ||
      /SwiftShader|llvmpipe|softpipe|Android Emulator|Mesa OffScreen/i.test(r)) return "emulator";
  if (/Android/i.test(ua)) return hints.touch === false ? "emulator" : "android";
  if (/iPhone|iPad|iPod/i.test(ua)) return "ios";
  return "desktop";
}

/** The device id comes from the app (localStorage) or, for link opens, a first-party cookie. */
export async function resolveDevice(req: Req, hints: DeviceHints = {}): Promise<{ id: string; type: DeviceType; cookie?: string }> {
  let id = hints.device_id && /^[A-Za-z0-9_-]{8,40}$/.test(hints.device_id) ? hints.device_id : cookies(req).vf_dev;
  let cookie: string | undefined;
  if (!id || !/^[A-Za-z0-9_-]{8,40}$/.test(id)) {
    id = randomBytes(12).toString("base64url");
  }
  if (cookies(req).vf_dev !== id) cookie = setCookie("vf_dev", id, 400 * 86_400, false);
  const type = deviceType(String(req.headers["user-agent"] ?? ""), hints);
  // Keep the most suspicious type ever seen for a device.
  await q(`insert into devices (id, device_type) values ($1, $2)
           on conflict (id) do update set device_type = case when excluded.device_type = 'emulator' then 'emulator' else devices.device_type end`,
         [id, type]);
  return { id, type, cookie };
}

// ---------------------------------------------------------------- networks
// A network is the /24 (IPv4) or /48 (IPv6) the request came from, stored only as a hash.
// Hosting networks are recognised from a short list of cloud ranges. This is a simplified hook:
// production would use an IP-to-ASN database (e.g. a free ASN lite file) to label hosting and VPN networks.
const CLOUD_V4_PREFIXES = [/^3\./, /^13\./, /^18\./, /^34\./, /^35\./, /^52\./, /^54\./, /^104\.196\./, /^104\.199\./,
  /^159\.89\./, /^167\.99\./, /^134\.209\./, /^138\.68\./, /^139\.59\./, /^128\.199\./, /^178\.128\./, /^165\.22\./,
  /^45\.33\./, /^172\.104\./, /^139\.162\./, /^95\.216\./, /^135\.181\./, /^65\.21\./];

export function netOf(ip: string): { key: string; type: NetType } {
  const v4 = ip.replace(/^::ffff:/, "");
  if (/^\d+\.\d+\.\d+\.\d+$/.test(v4)) {
    const key = v4.split(".").slice(0, 3).join(".");
    return { key, type: CLOUD_V4_PREFIXES.some((r) => r.test(v4)) ? "datacenter" : "residential" };
  }
  return { key: ip.split(":").slice(0, 3).join(":"), type: "residential" };
}

export async function resolveNet(req: Req): Promise<{ id: string; type: NetType }> {
  const { key, type } = netOf(clientIp(req));
  const id = "net_" + sha(secret() + key).slice(0, 16);
  await q(`insert into networks (id, net_type) values ($1, $2) on conflict (id) do nothing`, [id, type]);
  return { id, type };
}
