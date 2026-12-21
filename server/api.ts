// All API routes, dispatched from one serverless function (api/router.ts) and from the Vite dev server.
import { createHash } from "node:crypto";
import { migrate, one, q } from "./db.js";
import { HttpError, cookies, escapeHtml, readJson, sendHtml, sendJson, type Req, type Res } from "./http.js";
import {
  adminKey, ownerKey, clearSessionCookie, hmac, isDemoMode, newId, resolveDevice, resolveNet, secret, sessionAccount,
  sessionCookie, sha, type DeviceHints,
} from "./identity.js";
import { QUIZ, QUIZ_LENGTH } from "./demo.js";
import {
  dayDate, dayIndex, getChallenge, getModel, invalidateCache, loadChallenge, mytMs, payout, settle, type Challenge,
} from "./settle.js";
import { HOLDOUT } from "./model/holdout.js";
import { ACTION_PRICE_RM, DAILY_CAP_RM, MYT_OFFSET_MS, type ActionType, type RuledAction } from "./engine/types.js";
import { PETCHECK_THRESHOLD } from "./engine/petcheck.js";
import { NEAR_DUP_BITS, PHOTO_MAX_AGE_H, QUIZ_MIN_MEAN_MS, SHARE_MIN_OPENERS } from "./engine/rules.js";
import { petBoost, waitedLong } from "./petboost.js";
import { SIGNAL_TEXT } from "./engine/scorer.js";
import { decodeEmbed } from "../shared/photomatch.js";
import { portraitSvg } from "../shared/portrait.js";
import { careUpdates, postCareUpdate, reviewCareUpdate, shelterMoney } from "./care.js";

const MAX_ACTIONS_PER_DAY = 30;
const round2 = (x: number) => Math.round(x * 100) / 100;
const todayMyt = () => new Date(mytMs(Date.now())).toISOString().slice(0, 10);

type Handler = (req: Req, res: Res, url: URL) => Promise<void>;

// ---------------------------------------------------------------- helpers
async function requireAccount(req: Req) {
  const id = sessionAccount(req);
  const acct = id ? await one<any>(`select * from accounts where id = $1`, [id]) : undefined;
  if (!acct) throw new HttpError(401, "Please sign in first.");
  return acct;
}
function requireAdmin(req: Req) {
  const key = adminKey();
  if (!key || req.headers["x-admin-key"] !== key) throw new HttpError(403, "Reviewer key needed.");
}
async function context(req: Req, hints: DeviceHints) {
  const [dev, net] = await Promise.all([resolveDevice(req, hints), resolveNet(req)]);
  const headers: Record<string, string> = dev.cookie ? { "Set-Cookie": dev.cookie } : {};
  return { dev, net, headers };
}
async function guardRate(acctId: string, c: Challenge) {
  const start = new Date(Date.parse(`${todayMyt()}T00:00:00Z`) - MYT_OFFSET_MS);
  const n = Number((await one<any>(`select count(*) as n from actions where account_id = $1 and challenge_id = $2 and ts >= $3`,
    [acctId, c.id, start]))!.n);
  if (n >= MAX_ACTIONS_PER_DAY) throw new HttpError(429, "That's plenty of kindness for today. Come back tomorrow!");
}
async function insertAction(c: Challenge, acct: any, type: ActionType, ctx: Awaited<ReturnType<typeof context>>, extra: Record<string, unknown>) {
  const id = newId(type === "share_pet" ? "sh" : "act");
  const cols = ["id", "challenge_id", "account_id", "ts", "action_type", "device_id", "net_id", ...Object.keys(extra)];
  const vals = [id, c.id, acct.id, new Date(), type, ctx.dev.id, ctx.net.id, ...Object.values(extra)];
  await q(`insert into actions (${cols.join(",")}) values (${cols.map((_, i) => `$${i + 1}`).join(",")})`, vals);
  invalidateCache();
  return id;
}
const quizFor = (acctId: string, day: string) => {
  const order = QUIZ.map((x) => ({ x, k: createHash("sha256").update(`${acctId}|${day}|${x.id}`).digest("hex") }))
    .sort((a, b) => a.k.localeCompare(b.k)).slice(0, QUIZ_LENGTH).map((o) => o.x);
  return order;
};
const visitToken = (shelter: any, date: string) => hmac(shelter.qr_secret, `${shelter.id}|${date}`).slice(0, 12);
function haversineKm(a: [number, number], b: [number, number]) {
  const r = (d: number) => (d * Math.PI) / 180, R = 6371;
  const dl = r(b[0] - a[0]), dn = r(b[1] - a[1]);
  const h = Math.sin(dl / 2) ** 2 + Math.cos(r(a[0])) * Math.cos(r(b[0])) * Math.sin(dn / 2) ** 2;
  return 2 * R * Math.asin(Math.sqrt(h));
}

/** What the basic checks say about one action right now (before the day is settled). */
function actionCheck(a: RuledAction | undefined, type: string): { ok: boolean; note: string } {
  if (!a) return { ok: false, note: "Being checked" };
  switch (type) {
    case "share_pet":
      return a.n_openers >= SHARE_MIN_OPENERS ? { ok: true, note: `Opened by ${a.n_openers} people` }
        : { ok: false, note: `Opened by ${a.n_openers} of ${SHARE_MIN_OPENERS} people needed (within 48 hours)` };
    case "pet_moment":
      if (a.pet_prob === null || a.pet_prob === undefined) return { ok: false, note: "The cat-and-dog check could not run" };
      if (a.pet_prob < PETCHECK_THRESHOLD) return { ok: false, note: "This photo doesn't look like a cat or dog" };
      if (a.dup_near) return { ok: false, note: "This photo matches an earlier photo from someone else" };
      if ((a.photo_age_h ?? 0) > PHOTO_MAX_AGE_H) return { ok: false, note: "Photo taken more than 24 hours ago" };
      break;
    case "myth_quiz":
      if ((a.quiz_mean_ms ?? 0) < QUIZ_MIN_MEAN_MS) return { ok: false, note: "Answered too fast to have read the questions" };
      break;
    case "shelter_visit":
      if (a.qr_ok !== 1) return { ok: false, note: "Shelter code not valid today" };
      if (a.distance_km === null || a.distance_km === undefined) return { ok: false, note: "Location not shared" };
      if (a.distance_km > 1) return { ok: false, note: `${a.distance_km.toFixed(1)} km from the shelter` };
      break;
  }
  if (a.rule_ok && a.rule_pay_rm === 0) return { ok: false, note: a.price_rm === 0 ? "One of these a day counts" : "Daily RM3 limit reached" };
  return { ok: !!a.rule_ok, note: "Passed the basic checks" };
}

// ---------------------------------------------------------------- routes
const routes: Record<string, Handler> = {
  "GET state": async (req, res) => {
    const c = await getChallenge();
    const shelters = await q<any>(`select id, name, state, blurb from shelters order by name`);
    const pets = (await q<any>(`select * from pets order by name`)).map((p) => ({ ...p, boost: petBoost(p.id), waited_long: waitedLong(p.id) }));
    const paid = Number((await one<any>(`select coalesce(sum(amount_rm),0) s from ledger where challenge_id=$1`, [c.id]))!.s);
    const people = Number((await one<any>(`select count(distinct account_id) n from actions where challenge_id=$1`, [c.id]))!.n);
    const id = sessionAccount(req);
    const me = id ? await one<any>(`select id, nickname, shelter_id from accounts where id = $1`, [id]) : null;
    sendJson(res, 200, {
      challenge: { ...c, day: dayIndex(c), today: todayMyt() }, shelters, pets, prices: ACTION_PRICE_RM, daily_cap: DAILY_CAP_RM,
      totals: { paid_rm: round2(paid), people }, me, demo_mode: isDemoMode(),
    });
  },

  "POST auth/start": async (req, res) => {
    const { email } = await readJson(req);
    const e = String(email ?? "").trim().toLowerCase();
    if (!/^[^\s@]{1,64}@[^\s@]{1,190}\.[^\s@]{2,}$/.test(e)) throw new HttpError(400, "Please enter a valid email address.");
    const prev = await one<any>(`select * from login_codes where email = $1`, [e]);
    const inWindow = prev && Date.now() - new Date(prev.window_start).getTime() < 3_600_000;
    if (inWindow && prev.sent_count >= 5) throw new HttpError(429, "Too many codes requested. Try again in an hour.");
    const code = String(100000 + (parseInt(sha(newId("c")).slice(0, 8), 16) % 900000));
    await q(`insert into login_codes (email, code_hash, expires_at, attempts, sent_count, window_start) values ($1,$2,$3,0,1,now())
             on conflict (email) do update set code_hash=$2, expires_at=$3, attempts=0,
               sent_count = case when $4 then login_codes.sent_count + 1 else 1 end,
               window_start = case when $4 then login_codes.window_start else now() end`,
           [e, sha(secret() + code), new Date(Date.now() + 10 * 60_000), !!inWindow]);
    const sent = await sendCodeEmail(e, code);
    // Demo mode: no email provider configured, so the code is shown on screen (a simulated hook).
    sendJson(res, 200, { sent, demo_code: sent ? undefined : isDemoMode() ? code : undefined });
  },

  "POST auth/verify": async (req, res) => {
    const { email, code, nickname, shelter_id } = await readJson(req);
    const e = String(email ?? "").trim().toLowerCase();
    const row = await one<any>(`select * from login_codes where email = $1`, [e]);
    if (!row || new Date(row.expires_at).getTime() < Date.now()) throw new HttpError(400, "That code has expired. Ask for a new one.");
    if (row.attempts >= 5) throw new HttpError(429, "Too many tries. Ask for a new code.");
    if (row.code_hash !== sha(secret() + String(code ?? "").trim())) {
      await q(`update login_codes set attempts = attempts + 1 where email = $1`, [e]);
      throw new HttpError(400, "That code isn't right.");
    }
    await q(`delete from login_codes where email = $1`, [e]);
    let acct = await one<any>(`select * from accounts where email = $1`, [e]);
    if (!acct) {
      const nick = String(nickname ?? "").trim().slice(0, 30) || e.split("@")[0].slice(0, 30);
      const sh = await one<any>(`select id from shelters where id = $1`, [shelter_id]) ?? await one<any>(`select id from shelters limit 1`);
      acct = { id: newId("acc"), nickname: nick, shelter_id: sh!.id };
      await q(`insert into accounts (id, email, nickname, shelter_id) values ($1,$2,$3,$4)`, [acct.id, e, acct.nickname, acct.shelter_id]);
    }
    sendJson(res, 200, { ok: true, account: { id: acct.id, nickname: acct.nickname } }, { "Set-Cookie": sessionCookie(acct.id) });
  },

  "POST auth/logout": async (_req, res) => sendJson(res, 200, { ok: true }, { "Set-Cookie": clearSessionCookie() }),

  "GET me": async (req, res) => {
    const acct = await requireAccount(req);
    const c = await getChallenge();
    const L = await loadChallenge(c, 15_000);
    const ruled = new Map(L.ruled.filter((a) => a.account_id === acct.id).map((a) => [a.action_id, a]));
    const acts = await q<any>(`select a.id, a.ts, a.action_type, a.pet_id, a.shelter_id, a.caption, a.quiz_correct, p.name as pet_name
                               from actions a left join pets p on p.id = a.pet_id where a.account_id = $1 and a.challenge_id = $2 order by a.ts desc`,
                              [acct.id, c.id]);
    const sets = await q<any>(`select * from settlements where account_id = $1 and challenge_id = $2 order by day desc`, [acct.id, c.id]);
    const setByDay = new Map(sets.map((s) => [s.day, s]));
    const paid = Number((await one<any>(`select coalesce(sum(amount_rm),0) s from ledger where account_id = $1`, [acct.id]))!.s);
    const days = new Map<number, any>();
    for (const a of acts) {
      const r = ruled.get(a.id);
      const day = r?.day ?? dayIndex(c, new Date(a.ts).getTime());
      if (!days.has(day)) {
        const s = setByDay.get(day);
        days.set(day, {
          day, date: dayDate(c, day), settles_on: dayDate(c, day + 3),
          status: s?.status ?? "pending", amount_rm: s ? Number(s.amount_rm) : 0,
          reasons: s ? JSON.parse(s.signals).map((x: string) => SIGNAL_TEXT[x] ?? x) : [],
          appeal_note: s?.appeal_note ?? null, reviewer_note: s?.reviewer_note ?? null, actions: [],
        });
      }
      const d = days.get(day);
      const check = actionCheck(r, a.action_type);
      const rulePay = r?.rule_pay_rm ?? 0;
      // A share's pay leans toward pets likely to wait longest (same rule as settle.ts payoutRows).
      const rm = round2(rulePay * (a.action_type === "share_pet" ? petBoost(a.pet_id) : 1));
      d.actions.push({ id: a.id, ts: a.ts, type: a.action_type, pet_name: a.pet_name, caption: a.caption,
        quiz_correct: a.quiz_correct, rm, check, share_url: a.action_type === "share_pet" ? `/s/${a.id}` : undefined });
      if (!setByDay.has(day)) { d._rule = (d._rule ?? 0) + rulePay; d._boosted = (d._boosted ?? 0) + rulePay * (a.action_type === "share_pet" ? petBoost(a.pet_id) : 1); }
    }
    for (const d of days.values()) {
      if (d._rule !== undefined) d.amount_rm = round2(Math.min(d._boosted, Math.max(DAILY_CAP_RM, d._rule)));
      delete d._rule; delete d._boosted;
    }
    sendJson(res, 200, { account: { id: acct.id, nickname: acct.nickname, shelter_id: acct.shelter_id },
      paid_rm: round2(paid), days: [...days.values()].sort((x, y) => y.day - x.day) });
  },

  "POST share": async (req, res) => {
    const acct = await requireAccount(req);
    const body = await readJson(req);
    const c = await getChallenge();
    await guardRate(acct.id, c);
    const pet = await one<any>(`select * from pets where id = $1`, [body.pet_id]);
    if (!pet) throw new HttpError(400, "Pick a pet to share.");
    const ctx = await context(req, body.hints ?? {});
    const id = await insertAction(c, acct, "share_pet", ctx, { pet_id: pet.id, shelter_id: pet.shelter_id });
    sendJson(res, 200, { id, url: `/s/${id}`, pet: pet.name }, ctx.headers);
  },

  "POST moment": async (req, res) => {
    const acct = await requireAccount(req);
    const b = await readJson(req);
    const c = await getChallenge();
    await guardRate(acct.id, c);
    if (!/^[0-9a-f]{16}$/.test(String(b.photo_hash ?? ""))) throw new HttpError(400, "Photo could not be read.");
    const mirror = /^[0-9a-f]{16}$/.test(String(b.photo_hash_mirror ?? "")) ? String(b.photo_hash_mirror) : null;
    const embed = decodeEmbed(String(b.photo_embed ?? "")) ? String(b.photo_embed) : null;
    const embedMirror = embed && decodeEmbed(String(b.photo_embed_mirror ?? "")) ? String(b.photo_embed_mirror) : null;
    const thumb = String(b.thumb ?? "");
    if (!thumb.startsWith("data:image/jpeg;base64,") || thumb.length > 120_000) throw new HttpError(400, "Photo preview is missing or too large.");
    let age: number | null = null;
    if (b.exif_time && /^\d{4}:\d{2}:\d{2} \d{2}:\d{2}:\d{2}$/.test(b.exif_time)) {
      // EXIF times have no time zone; treat them as Malaysia time.
      const [d, t] = String(b.exif_time).split(" ");
      const taken = Date.parse(`${d.replace(/:/g, "-")}T${t}Z`) - MYT_OFFSET_MS;
      age = Math.max(0, (Date.now() - taken) / 3_600_000);
    }
    const pet_prob = typeof b.pet_prob === "number" && b.pet_prob >= 0 && b.pet_prob <= 1 ? b.pet_prob : null;
    const ctx = await context(req, b.hints ?? {});
    const id = await insertAction(c, acct, "pet_moment", ctx, {
      photo_hash: b.photo_hash, photo_hash_mirror: mirror, photo_embed: embed, photo_embed_mirror: embedMirror, photo_age_h: age, exif_missing: b.exif_time ? 0 : 1, pet_prob,
      thumb, caption: String(b.caption ?? "").slice(0, 140), shelter_id: acct.shelter_id,
    });
    sendJson(res, 200, { id }, ctx.headers);
  },

  "GET quiz": async (req, res) => {
    const acct = await requireAccount(req);
    sendJson(res, 200, { questions: quizFor(acct.id, todayMyt()).map(({ id, text }) => ({ id, text })) });
  },

  "POST quiz": async (req, res) => {
    const acct = await requireAccount(req);
    const b = await readJson(req);
    const c = await getChallenge();
    await guardRate(acct.id, c);
    const qs = quizFor(acct.id, todayMyt());
    const answers: { id: string; answer: boolean; ms: number }[] = Array.isArray(b.answers) ? b.answers : [];
    if (answers.length !== qs.length || answers.some((a, i) => a.id !== qs[i].id)) throw new HttpError(400, "Please answer all the questions.");
    const ms = answers.map((a) => Math.min(Math.max(Number(a.ms) || 0, 0), 600_000));
    const mean = ms.reduce((s, x) => s + x, 0) / ms.length;
    const sd = Math.sqrt(ms.reduce((s, x) => s + (x - mean) ** 2, 0) / ms.length);
    const correct = answers.filter((a, i) => a.answer === qs[i].answer).length;
    const ctx = await context(req, b.hints ?? {});
    const id = await insertAction(c, acct, "myth_quiz", ctx, { quiz_mean_ms: mean, quiz_sd_ms: sd, quiz_correct: correct, shelter_id: acct.shelter_id });
    sendJson(res, 200, { id, correct, total: qs.length,
      results: qs.map((x, i) => ({ id: x.id, text: x.text, answer: x.answer, yours: answers[i].answer, explain: x.explain })) }, ctx.headers);
  },

  "POST visit": async (req, res) => {
    const acct = await requireAccount(req);
    const b = await readJson(req);
    const c = await getChallenge();
    await guardRate(acct.id, c);
    const sh = await one<any>(`select * from shelters where id = $1`, [b.shelter_id]);
    if (!sh) throw new HttpError(400, "Unknown shelter.");
    const today = todayMyt(), yday = new Date(Date.parse(`${today}T00:00:00Z`) - 86_400_000).toISOString().slice(0, 10);
    let qrOk = [today, yday].some((d) => visitToken(sh, d) === String(b.token ?? ""));
    let dist: number | null = typeof b.lat === "number" && typeof b.lng === "number" ? haversineKm([b.lat, b.lng], [sh.lat, sh.lng]) : null;
    let caption: string | null = null;
    if (b.simulate) {
      // Demo only: judges cannot travel to a fictional shelter, so the demo can simulate being there.
      if (!isDemoMode()) throw new HttpError(400, "Simulated visits are only available in the demo.");
      qrOk = true; dist = 0.05; caption = "demo: simulated visit";
    }
    const ctx = await context(req, b.hints ?? {});
    const id = await insertAction(c, acct, "shelter_visit", ctx, { shelter_id: sh.id, qr_ok: qrOk ? 1 : 0, distance_km: dist, caption });
    sendJson(res, 200, { id, qr_ok: qrOk, distance_km: dist === null ? null : round2(dist) }, ctx.headers);
  },

  "POST open-hints": async (req, res) => {
    const b = await readJson(req);
    const o = await one<any>(`select device_id from opens where id = $1`, [String(b.open_id ?? "")]);
    if (o && cookies(req).vf_dev === o.device_id) await resolveDevice(req, { ...(b.hints ?? {}), device_id: o.device_id });
    sendJson(res, 200, { ok: true });
  },

  "POST appeal": async (req, res) => {
    const acct = await requireAccount(req);
    const b = await readJson(req);
    const c = await getChallenge();
    const s = await one<any>(`select * from settlements where challenge_id=$1 and account_id=$2 and day=$3`, [c.id, acct.id, Number(b.day)]);
    if (!s || !["held", "rejected"].includes(s.status)) throw new HttpError(400, "Only held or rejected days can be appealed.");
    await q(`update settlements set status='appealed', appeal_note=$4 where challenge_id=$1 and account_id=$2 and day=$3`,
      [c.id, acct.id, Number(b.day), String(b.note ?? "").slice(0, 500)]);
    sendJson(res, 200, { ok: true });
  },

  "GET sponsor": async (_req, res) => sendJson(res, 200, await sponsorDashboard()),

  "GET shelter": async (_req, res, url) => {
    const c = await getChallenge();
    const id = url.searchParams.get("id");
    const sh = await one<any>(`select id, name, state, blurb from shelters where id = $1`, [id]);
    if (!sh) throw new HttpError(404, "Shelter not found");
    const total = Number((await one<any>(`select coalesce(sum(amount_rm),0) s from ledger where challenge_id=$1 and shelter_id=$2`, [c.id, id]))!.s);
    const byDay = await q<any>(`select day, sum(amount_rm) s from ledger where challenge_id=$1 and shelter_id=$2 group by day order by day`, [c.id, id]);
    const people = Number((await one<any>(`select count(distinct account_id) n from ledger where challenge_id=$1 and shelter_id=$2`, [c.id, id]))!.n);
    const money = (await shelterMoney(c, id!)).get(id!) ?? { earned_rm: 0, released_rm: 0, waiting_rm: 0 };
    sendJson(res, 200, { shelter: sh, total_rm: round2(total), people, money,
      by_day: byDay.map((r) => ({ date: dayDate(c, Number(r.day)), rm: round2(Number(r.s)) })), feed: await moments(c, id!),
      care: (await careUpdates(c, { shelterId: id!, limit: 12 })).filter((u) => u.status !== "declined") });
  },

  "GET feed": async (_req, res) => sendJson(res, 200, { moments: await moments(await getChallenge()) }),

  "GET admin/review": async (req, res) => {
    requireAdmin(req);
    const c = await getChallenge();
    const rows = await q<any>(`select s.*, a.nickname, a.is_seed, a.seed_label from settlements s join accounts a on a.id = s.account_id
                               where s.challenge_id = $1 and s.status in ('held','appealed','rejected') and s.amount_rm > 0 order by
                               case s.status when 'appealed' then 0 when 'held' then 1 else 2 end, s.day desc limit 200`, [c.id]);
    const L = await loadChallenge(c, 15_000);
    sendJson(res, 200, { thresholds: getModel().thresholds, items: rows.map((r) => {
      const acts = L.ruled.filter((a) => a.account_id === r.account_id && a.day === r.day);
      return { account_id: r.account_id, nickname: r.nickname, day: r.day, date: dayDate(c, r.day), status: r.status,
        decision: r.decision, score: Number(r.score), amount_rm: Number(r.amount_rm), appeal_note: r.appeal_note,
        simulated: r.is_seed ? r.seed_label : null,
        reasons: JSON.parse(r.signals).map((x: string) => SIGNAL_TEXT[x] ?? x),
        actions: Object.entries(acts.reduce((m: Record<string, number>, a) => ({ ...m, [a.action_type]: (m[a.action_type] ?? 0) + 1 }), {}))
          .map(([t, n]) => `${n} × ${t.replace("_", " ")}`) };
    }) });
  },

  "POST admin/review": async (req, res) => {
    requireAdmin(req);
    const b = await readJson(req);
    const c = await getChallenge();
    const s = await one<any>(`select * from settlements where challenge_id=$1 and account_id=$2 and day=$3`, [c.id, b.account_id, Number(b.day)]);
    if (!s || !["held", "appealed", "rejected"].includes(s.status)) throw new HttpError(400, "Nothing to review for that day.");
    const status = b.approve ? "approved" : "denied";
    await q(`update settlements set status=$4, reviewer_note=$5, reviewed_at=now() where challenge_id=$1 and account_id=$2 and day=$3`,
      [c.id, b.account_id, Number(b.day), status, String(b.note ?? "").slice(0, 500)]);
    let paid = 0;
    if (b.approve && Number(s.amount_rm) > 0) {
      invalidateCache();
      paid = await payout(c, await loadChallenge(c), b.account_id, Number(b.day), Number(s.amount_rm));
    }
    sendJson(res, 200, { ok: true, status, paid_rm: paid });
  },

  "POST admin/settle": async (req, res) => {
    requireAdmin(req);
    const b = await readJson(req);
    if (b.demo_now && !isDemoMode()) throw new HttpError(400, "Settling early is only available in the demo.");
    sendJson(res, 200, await settle(await getChallenge(), { demoNow: !!b.demo_now }));
  },

  "POST admin/seed": async (req, res) => {
    // Loads the fictional demo challenge and the simulated history into an empty database (demo only).
    requireAdmin(req);
    if (!isDemoMode()) throw new HttpError(400, "Seeding is only available in demo mode.");
    const b = await readJson(req);
    const has = await one<any>(`select count(*) n from challenges`);
    if (Number(has?.n ?? 0) > 0 && !b.reset) throw new HttpError(409, "Demo data is already loaded. Send reset: true to wipe and reload.");
    if (Number(has?.n ?? 0) > 0 && (!ownerKey() || req.headers["x-owner-key"] !== ownerKey()))
      throw new HttpError(403, "Wiping the demo needs the owner key, which judges don't have.");
    const { seed } = await import("../scripts/seed.js");
    const log = await seed(b.reset ? ["--reset"] : []);
    invalidateCache();
    sendJson(res, 200, { ok: true, log });
  },

  "GET admin/qr": async (req, res) => {
    requireAdmin(req);
    const date = todayMyt();
    const shelters = await q<any>(`select * from shelters order by name`);
    sendJson(res, 200, { date, shelters: shelters.map((s) => ({ id: s.id, name: s.name, path: `/#/visit?s=${s.id}&t=${visitToken(s, date)}` })) });
  },

  "GET admin/care": async (req, res) => {
    requireAdmin(req);
    const c = await getChallenge();
    const pets = await q<any>(`select p.id, p.name, p.species, p.shelter_id, sh.name as shelter from pets p join shelters sh on sh.id = p.shelter_id order by sh.name, p.name`);
    sendJson(res, 200, { pets, waiting: await careUpdates(c, { status: "review", limit: 50 }), recent: await careUpdates(c, { limit: 12 }) });
  },

  "POST admin/care": async (req, res) => {
    // In the demo a shelter's staff use the reviewer key; a real deployment gives each shelter its own sign-in.
    requireAdmin(req);
    const b = await readJson(req);
    sendJson(res, 200, await postCareUpdate(await getChallenge(), b));
  },

  "POST admin/care-review": async (req, res) => {
    requireAdmin(req);
    const b = await readJson(req);
    const released_rm = await reviewCareUpdate(await getChallenge(), String(b.id ?? ""), !!b.approve, String(b.note ?? ""));
    sendJson(res, 200, { ok: true, released_rm });
  },

  "GET cron/settle": async (req, res) => {
    const want = process.env.CRON_SECRET;
    if (!want || req.headers.authorization !== `Bearer ${want}`) throw new HttpError(401, "Unauthorised");
    const result = await settle(await getChallenge());
    const removed = await removeTestSignups();
    if (removed) console.log(`Removed ${removed} test sign-up(s) with no actions`);
    sendJson(res, 200, { ...result, removed_test_signups: removed });
  },
};

async function moments(c: Challenge, shelterId?: string) {
  const rows = await q<any>(`select a.id, a.ts, a.thumb, a.caption, ac.nickname, sh.name as shelter from actions a
      join accounts ac on ac.id = a.account_id left join shelters sh on sh.id = a.shelter_id
      left join settlements s on s.challenge_id = a.challenge_id and s.account_id = a.account_id
        and s.day = floor((extract(epoch from a.ts) * 1000 + ${MYT_OFFSET_MS} - $2) / 86400000)
      where a.challenge_id = $1 and a.action_type = 'pet_moment' and a.thumb is not null
        and coalesce(s.status, 'pending') in ('paid','approved','pending') ${shelterId ? "and a.shelter_id = $3" : ""}
      order by a.ts desc limit 12`, shelterId ? [c.id, Date.parse(`${c.start_date}T00:00:00Z`), shelterId] : [c.id, Date.parse(`${c.start_date}T00:00:00Z`)]);
  return rows.map((r) => ({ id: r.id, ts: r.ts, thumb: r.thumb, caption: r.caption, nickname: r.nickname, shelter: r.shelter }));
}

async function sponsorDashboard() {
  const c = await getChallenge();
  const L = await loadChallenge(c, 15_000);
  const sets = await q<any>(`select s.*, a.is_seed, a.seed_label from settlements s join accounts a on a.id = s.account_id where s.challenge_id = $1`, [c.id]);
  const ledger = await q<any>(`select l.shelter_id, sh.name, sum(l.amount_rm) s, count(distinct l.account_id) n from ledger l
                               join shelters sh on sh.id = l.shelter_id where l.challenge_id = $1 group by l.shelter_id, sh.name order by s desc`, [c.id]);
  const paid = ledger.reduce((s, r) => s + Number(r.s), 0);
  const settled = new Map(sets.map((s) => [`${s.account_id}|${s.day}`, s]));
  const sum = (st: string[]) => sets.filter((s) => st.includes(s.status)).reduce((x, s) => x + Number(s.amount_rm), 0);
  const attempted = L.ruled.reduce((s, a) => s + ACTION_PRICE_RM[a.action_type], 0);
  const ruleAllowed = L.ruled.reduce((s, a) => s + a.rule_pay_rm, 0);
  const pending = L.ruled.filter((a) => !settled.has(`${a.account_id}|${a.day}`)).reduce((s, a) => s + a.rule_pay_rm, 0);
  const verified: Record<string, number> = { share_pet: 0, pet_moment: 0, myth_quiz: 0, shelter_visit: 0 };
  for (const a of L.ruled) {
    const s = settled.get(`${a.account_id}|${a.day}`);
    if (a.rule_pay_rm > 0 && s && ["paid", "approved"].includes(s.status)) verified[a.action_type]++;
  }
  const days = new Map<number, { paid: number; stopped: number; review: number }>();
  for (const s of sets) {
    const d = days.get(s.day) ?? { paid: 0, stopped: 0, review: 0 };
    const amt = Number(s.amount_rm);
    if (["paid", "approved"].includes(s.status)) d.paid += amt;
    else if (["rejected", "denied"].includes(s.status)) d.stopped += amt;
    else d.review += amt;
    days.set(s.day, d);
  }
  // Simulated history only: we know which accounts were cheating, so we can show how much of their money was stopped.
  const seedSets = sets.filter((s) => s.is_seed);
  const cheatSets = seedSets.filter((s) => s.seed_label && s.seed_label !== "honest");
  const honestSets = seedSets.filter((s) => s.seed_label === "honest");
  const amt = (xs: any[], st: string[]) => xs.filter((s) => st.includes(s.status)).reduce((x, s) => x + Number(s.amount_rm), 0);
  const care = await shelterMoney(c);
  const careTotal = [...care.values()].reduce((x, r) => ({ released: x.released + r.released_rm, waiting: x.waiting + r.waiting_rm }), { released: 0, waiting: 0 });
  const m = getModel();
  const v = m.validation ?? {};
  const final = v["4. Boosted trees + graph + extreme signals"] ?? Object.values(v).pop() ?? {};
  return {
    challenge: { ...c, day: dayIndex(c) },
    money: { budget_rm: c.budget_rm, paid_rm: round2(paid), pending_rm: round2(pending), in_review_rm: round2(sum(["held", "appealed"])),
      stopped_by_model_rm: round2(sum(["rejected", "denied"])), not_paid_by_rules_rm: round2(attempted - ruleAllowed),
      released_after_care_rm: round2(careTotal.released), waiting_for_care_update_rm: round2(careTotal.waiting) },
    care_updates: (await careUpdates(c, { limit: 8 })).filter((u) => u.status !== "declined"),
    verified_actions: verified,
    people: new Set(L.ruled.map((a) => a.account_id)).size,
    shelters: ledger.map((r) => ({ id: r.shelter_id, name: r.name, rm: round2(Number(r.s)), people: Number(r.n),
      waiting_rm: care.get(r.shelter_id)?.waiting_rm ?? 0 })),
    by_day: [...days].sort((a, b) => a[0] - b[0]).map(([d, x]) => ({ date: dayDate(c, d), paid: round2(x.paid), stopped: round2(x.stopped), review: round2(x.review) })),
    simulated: seedSets.length ? {
      cheat_rm: round2(amt(cheatSets, ["paid", "approved", "held", "appealed", "rejected", "denied"])),
      cheat_paid_rm: round2(amt(cheatSets, ["paid", "approved"])),
      honest_rm: round2(amt(honestSets, ["paid", "approved", "held", "appealed", "rejected", "denied"])),
      honest_paid_rm: round2(amt(honestSets, ["paid", "approved"])),
      honest_review_rm: round2(amt(honestSets, ["held", "appealed"])),
    } : null,
    model: {
      thresholds: m.thresholds, trees: m.trees.length, features: m.features.length,
      validation: final,
      rules_only: v["0. Rules only"] ?? null,
      holdout: HOLDOUT,
    },
  };
}

// ---------------------------------------------------------------- email (optional)
async function sendCodeEmail(email: string, code: string): Promise<boolean> {
  const key = process.env.RESEND_API_KEY, from = process.env.EMAIL_FROM;
  if (!key || !from) return false;
  const r = await fetch("https://api.resend.com/emails", {
    method: "POST", headers: { Authorization: `Bearer ${key}`, "Content-Type": "application/json" },
    body: JSON.stringify({ from, to: email, subject: `Your VeriFur code: ${code}`,
      text: `Your VeriFur Kindness sign-in code is ${code}. It expires in 10 minutes.` }),
  });
  return r.ok;
}

// ---------------------------------------------------------------- share pages
const PREVIEW_BOTS = /facebookexternalhit|Facebot|WhatsApp|TelegramBot|Twitterbot|Slackbot|Discordbot|LinkedInBot|Googlebot|bingbot|Applebot/i;

export async function sharePage(req: Req, res: Res, shareId: string) {
  await migrate();
  const s = await one<any>(`select a.id, a.account_id, a.ts, p.*, sh.name as shelter_name, ac.nickname from actions a
                            join pets p on p.id = a.pet_id join shelters sh on sh.id = p.shelter_id join accounts ac on ac.id = a.account_id
                            where a.id = $1 and a.action_type = 'share_pet'`, [shareId]);
  if (!s) return sendHtml(res, 404, "<h1>This link has expired</h1>");
  let openId = "", headers: Record<string, string> = {};
  if (!PREVIEW_BOTS.test(String(req.headers["user-agent"] ?? ""))) {
    const [dev, net] = await Promise.all([resolveDevice(req), resolveNet(req)]);
    openId = newId("op");
    await q(`insert into opens (id, share_id, ts, device_id, net_id) values ($1,$2,now(),$3,$4)`, [openId, shareId, dev.id, net.id]);
    invalidateCache();
    if (dev.cookie) headers = { "Set-Cookie": dev.cookie };
  }
  const name = escapeHtml(s.name), blurb = escapeHtml(s.blurb);
  sendHtml(res, 200, `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Meet ${name} – VeriFur Kindness</title>
<meta property="og:title" content="Meet ${name}, waiting at ${escapeHtml(s.shelter_name)}"><meta property="og:description" content="${blurb}">
<style>body{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;margin:0;background:#fdf8f1;color:#2b2420}
main{max-width:420px;margin:0 auto;padding:28px 20px;text-align:center}.card{background:#fff;border-radius:20px;padding:24px;box-shadow:0 2px 12px #0001}
h1{font-size:26px;margin:12px 0 4px}.muted{color:#7a6e66;font-size:14px}p{line-height:1.5}
a.btn{display:inline-block;margin-top:14px;background:#c2410c;color:#fff;text-decoration:none;padding:12px 20px;border-radius:999px;font-weight:600}
.note{font-size:12px;color:#7a6e66;margin-top:18px}</style></head><body><main><div class="card">
${portraitSvg(s.species, s.colour, 150)}
<h1>${name}</h1><div class="muted">${escapeHtml(s.species)} · ${escapeHtml(s.age_text)} · ${escapeHtml(s.shelter_name)}</div>
<p>${blurb}</p><p class="muted">${escapeHtml(s.nickname)} shared ${name} as part of a kindness challenge. Thank you for taking a look!</p>
<a class="btn" href="/">Do a kindness for a rescue pet</a>
<div class="note">Demo: ${name} and ${escapeHtml(s.shelter_name)} are fictional.</div></div></main>
${openId ? `<script>(function(){try{var c=document.createElement("canvas"),g=c.getContext("webgl"),r="";if(g){var e=g.getExtension("WEBGL_debug_renderer_info");r=e?g.getParameter(e.UNMASKED_RENDERER_WEBGL):""}
fetch("/api/open-hints",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({open_id:${JSON.stringify(openId)},hints:{webdriver:!!navigator.webdriver,renderer:r,touch:"ontouchstart" in window}})})}catch(e){}})()</script>` : ""}
</body></html>`, headers);
}

// ---------------------------------------------------------------- dispatcher
export async function handleApi(req: Req, res: Res): Promise<void> {
  const url = new URL(req.url ?? "/", "http://local");
  try {
    await migrate();
    const share = url.pathname.match(/^\/s\/([A-Za-z0-9_-]{4,40})$/) ?? (url.searchParams.get("share") ? [null, url.searchParams.get("share")] : null);
    if (share) return await sharePage(req, res, share[1]!);
    const path = (url.searchParams.get("path") ?? url.pathname.replace(/^\/api\/?/, "")).replace(/\/$/, "");
    const h = routes[`${req.method} ${path}`];
    if (!h) throw new HttpError(404, "Not found");
    await h(req, res, url);
  } catch (e) {
    const err = e as HttpError;
    if (!(err instanceof HttpError)) console.error(e);
    sendJson(res, err instanceof HttpError ? err.status : 500, { error: err instanceof HttpError ? err.message : "Something went wrong." });
  }
}

/** Nightly housekeeping: sign-ups on the reserved example.com test domain that never did a kindness action
 *  (no actions, so no settlements or ledger rows) are removed, so test accounts don't linger in the demo. */
export async function removeTestSignups(): Promise<number> {
  const rows = await q<any>(`delete from accounts a where a.is_seed = false and lower(a.email) like '%@example.com'
                               and not exists (select 1 from actions x where x.account_id = a.id) returning a.email`);
  if (rows.length) await q(`delete from login_codes where email = any($1)`, [rows.map((r) => r.email)]);
  return rows.length;
}
