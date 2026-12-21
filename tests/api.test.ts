// End-to-end API test on an in-memory database: sign-in, the four actions, link opens, settlement, appeal, review.
process.env.VERIFUR_DB_DIR = "memory";
process.env.DEMO_MODE = "1";
import { test, before, after } from "node:test";
import assert from "node:assert/strict";
import { createServer, type Server } from "node:http";
import { handleApi, removeTestSignups } from "../server/api";
import { seed } from "../scripts/seed";
import { q } from "../server/db";

let server: Server, base = "";
before(async () => {
  await seed(["--no-history"]);
  server = createServer((req, res) => handleApi(req, res));
  await new Promise<void>((r) => server.listen(0, () => r()));
  base = `http://127.0.0.1:${(server.address() as any).port}`;
});
after(() => server.close());

class Client {
  jar: Record<string, string> = {};
  constructor(public ip: string, public ua = "Mozilla/5.0 (Linux; Android 14; Pixel 8) Mobile", public device = `dev${Math.random().toString(36).slice(2, 12)}`) {}
  async call(path: string, body?: any, headers: Record<string, string> = {}) {
    const r = await fetch(base + path, {
      method: body === undefined ? "GET" : "POST",
      headers: { "Content-Type": "application/json", "User-Agent": this.ua, "X-Forwarded-For": this.ip,
        Cookie: Object.entries(this.jar).map(([k, v]) => `${k}=${v}`).join("; "), ...headers },
      body: body === undefined ? undefined : JSON.stringify({ ...body, hints: { device_id: this.device, touch: true } }),
    });
    for (const c of r.headers.getSetCookie()) { const [kv] = c.split(";"); const i = kv.indexOf("="); this.jar[kv.slice(0, i)] = kv.slice(i + 1); }
    const text = await r.text();
    let json: any; try { json = JSON.parse(text); } catch { json = text; }
    return { status: r.status, json };
  }
  async signIn(email: string, nickname: string) {
    const s = await this.call("/api/auth/start", { email });
    assert.equal(s.status, 200); assert.ok(s.json.demo_code);
    const v = await this.call("/api/auth/verify", { email, code: s.json.demo_code, nickname, shelter_id: "kampung-meow" });
    assert.equal(v.status, 200, JSON.stringify(v.json));
  }
}
const ADMIN = { "x-admin-key": "demo-admin" };
const nowExif = () => {
  const d = new Date(Date.now() + 8 * 3600_000 - 3600_000);   // taken an hour ago, Malaysia time
  return d.toISOString().slice(0, 19).replace("T", " ").replace(/-/g, ":");
};
const THUMB = "data:image/jpeg;base64," + "A".repeat(200);

test("full kindness flow", async () => {
  const st = await new Client("1.1.1.1").call("/api/state");
  assert.equal(st.status, 200);
  assert.equal(st.json.pets.length, 8);

  const aisyah = new Client("60.50.1.10");
  assert.equal((await aisyah.call("/api/share", { pet_id: "comot" })).status, 401, "must sign in first");
  const bad = await aisyah.call("/api/auth/verify", { email: "a@x.my", code: "000000" });
  assert.equal(bad.status, 400);
  await aisyah.signIn("aisyah@example.my", "Aisyah");

  // share, then opens from two friends on other networks and one from Aisyah's own phone
  const sh = await aisyah.call("/api/share", { pet_id: "comot" });
  assert.equal(sh.status, 200);
  const sharePath = sh.json.url;
  const own = await aisyah.call(sharePath);            // her own phone (same device cookie): not counted
  assert.equal(own.status, 200);
  const friend1 = await new Client("175.140.2.20").call(sharePath);
  assert.match(String(friend1.json), /Comot/);
  await new Client("115.132.3.30").call(sharePath);
  await new Client("8.8.8.8", "WhatsApp/2.23").call(sharePath);   // link preview bot: not counted
  assert.equal(Number((await q(`select count(*) n from opens`))[0].n), 3);

  // quiz: read properly; a second quiz the same day is not paid
  const qz = await aisyah.call("/api/quiz");
  const answers = qz.json.questions.map((x: any) => ({ id: x.id, answer: false, ms: 4500 }));
  const r1 = await aisyah.call("/api/quiz", { answers });
  assert.equal(r1.status, 200); assert.equal(r1.json.total, 5);
  await aisyah.call("/api/quiz", { answers });

  // pet moment, fresh photo
  const m1 = await aisyah.call("/api/moment", { photo_hash: "f0e1d2c3b4a59687", exif_time: nowExif(), pet_prob: 0.93, thumb: THUMB, caption: "Comot sunbathing" });
  assert.equal(m1.status, 200, JSON.stringify(m1.json));

  // simulated shelter visit (demo)
  const v = await aisyah.call("/api/visit", { shelter_id: "bukit-ekor", simulate: true });
  assert.equal(v.status, 200); assert.equal(v.json.qr_ok, true);

  // a recycler posts a near-copy of Aisyah's photo (2 bits flipped) and a too-fast quiz
  const cheat = new Client("52.10.0.5", "Mozilla/5.0 HeadlessChrome/120");
  await cheat.signIn("cheat@example.my", "Copycat");
  await cheat.call("/api/moment", { photo_hash: "f0e1d2c3b4a59684", exif_time: nowExif(), pet_prob: 0.95, thumb: THUMB });
  const cq = await cheat.call("/api/quiz");
  await cheat.call("/api/quiz", { answers: cq.json.questions.map((x: any) => ({ id: x.id, answer: true, ms: 300 })) });

  const me = await aisyah.call("/api/me");
  const today = me.json.days[0];
  assert.equal(today.status, "pending");
  const byType = Object.fromEntries(today.actions.map((a: any) => [a.type + (a.rm ? "" : "_0"), a]));
  assert.equal(byType.share_pet.check.note, "Opened by 2 people");
  assert.equal(byType.share_pet.rm, 0.24);
  assert.ok(byType.pet_moment.check.ok);
  assert.ok(byType.shelter_visit.check.ok);
  assert.equal(byType.myth_quiz_0.check.note, "One of these a day counts");
  // RM2 visit + 0.5 moment + 0.3 share x Comot's long-wait boost 0.815 (0.24) + 0.2 quiz = RM2.94, under the RM3 cap
  assert.equal(today.amount_rm, 2.94);

  const cm = await cheat.call("/api/me");
  const notes = cm.json.days[0].actions.map((a: any) => a.check.note);
  assert.ok(notes.includes("This photo matches an earlier photo from someone else"), notes.join(" | "));
  assert.ok(notes.includes("Answered too fast to have read the questions"));
  const dev = await q(`select device_type from devices d join actions a on a.device_id = d.id join accounts ac on ac.id = a.account_id where ac.nickname = 'Copycat' limit 1`);
  assert.equal(dev[0].device_type, "emulator");

  // reviewer
  assert.equal((await aisyah.call("/api/admin/settle", { demo_now: true })).status, 403);
  const settled = await aisyah.call("/api/admin/settle", { demo_now: true }, ADMIN);
  assert.equal(settled.status, 200); assert.equal(settled.json.settled, 2);
  const me2 = await aisyah.call("/api/me");
  const st2 = me2.json.days[0].status;
  assert.ok(["paid", "held", "rejected"].includes(st2));
  if (st2 === "paid") assert.equal(me2.json.paid_rm, 2.94);

  // force a hold to exercise appeal + review
  await q(`update settlements set status = 'held' where account_id = (select id from accounts where nickname = 'Aisyah')`);
  await q(`delete from ledger where account_id = (select id from accounts where nickname = 'Aisyah')`);
  const day = me2.json.days[0].day;
  assert.equal((await aisyah.call("/api/appeal", { day, note: "We did it together at the office." })).status, 200);
  const queue = await aisyah.call("/api/admin/review", undefined, ADMIN);
  const item = queue.json.items.find((x: any) => x.nickname === "Aisyah");
  assert.equal(item.status, "appealed");
  const ok = await aisyah.call("/api/admin/review", { account_id: item.account_id, day, approve: true, note: "Thanks!" }, ADMIN);
  assert.equal(ok.json.paid_rm, 2.94);
  const led = await q(`select shelter_id, amount_rm from ledger where account_id = $1 order by shelter_id`, [item.account_id]);
  // visit -> Bukit Ekor (2.00), boosted share of Comot -> Kampung Meow (0.24) + moment and quiz -> her shelter Kampung Meow (0.70)
  assert.deepEqual(led.map((r) => [r.shelter_id, Number(r.amount_rm)]), [["bukit-ekor", 2], ["kampung-meow", 0.94]]);

  // reviewer-only demo seeding: refused without key, refused twice without reset
  assert.equal((await aisyah.call("/api/admin/seed", {})).status, 403);
  assert.equal((await aisyah.call("/api/admin/seed", {}, ADMIN)).status, 409);

  const sp = await aisyah.call("/api/sponsor");
  assert.equal(sp.status, 200);
  assert.equal(sp.json.money.paid_rm >= 2.94, true);
  assert.equal((await aisyah.call("/api/shelter?id=kampung-meow")).json.feed.length >= 1, true);
});

test("nightly housekeeping removes example.com test sign-ups that never acted", async () => {
  await new Client("60.50.9.1").signIn("tester@example.com", "Test sign-up");
  const keeper = new Client("60.50.9.2");
  await keeper.signIn("keeper@example.com", "Test with an action");
  assert.equal((await keeper.call("/api/share", { pet_id: "comot" })).status, 200);
  await new Client("60.50.9.3").signIn("real.person@example.my", "Real person");
  const removed = await removeTestSignups();
  assert.equal(removed, 1);
  const left = (await q<any>(`select email from accounts where email like '%example%'`)).map((r) => r.email);
  assert.ok(!left.includes("tester@example.com"));
  assert.ok(left.includes("keeper@example.com") && left.includes("real.person@example.my"));
  assert.equal(Number((await q(`select count(*) n from login_codes where email = 'tester@example.com'`))[0].n), 0);
});

test("the public reviewer key cannot wipe the demo; the owner key can reset and reload it", async () => {
  const c = new Client("9.9.9.9");
  assert.equal((await c.call("/api/admin/seed", { reset: true }, ADMIN)).status, 403);
  process.env.OWNER_KEY = "owner-test-key";
  const r = await c.call("/api/admin/seed", { reset: true }, { ...ADMIN, "x-owner-key": "owner-test-key" });
  assert.equal(r.status, 200, JSON.stringify(r.json));
  assert.ok(r.json.log.some((l: string) => l.startsWith("Settled")), r.json.log.join("\n"));
  const sp = await c.call("/api/sponsor");
  assert.ok(sp.json.simulated.cheat_rm > 0);
  assert.ok(sp.json.money.paid_rm > 500);
});
