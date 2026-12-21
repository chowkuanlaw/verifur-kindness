// Photo-match review: image features of a pet moment against the last 1,000 earlier photos.
process.env.VERIFUR_DB_DIR = "memory";
process.env.DEMO_MODE = "1";
import { test, before, after } from "node:test";
import assert from "node:assert/strict";
import { createServer, type Server } from "node:http";
import { cosine, decodeEmbed, encodeEmbed, EMBED_B64_LEN } from "../shared/photomatch";
import { photoMatches } from "../server/engine/photomatch";
import { handleApi } from "../server/api";
import { seed } from "../scripts/seed";
import { q } from "../server/db";

let seedN = 1;
const rand = () => { seedN = (seedN * 16807) % 2147483647; return seedN / 2147483647; };
const gauss = () => Math.sqrt(-2 * Math.log(rand() + 1e-12)) * Math.cos(2 * Math.PI * rand());
const vec = () => Array.from({ length: 1024 }, gauss);
const near = (v: number[], noise: number) => v.map((x) => x + noise * gauss());

test("features round-trip through base64 and keep their similarity", () => {
  const a = vec(), b = near(a, 0.3), c = vec();
  const ea = encodeEmbed(a);
  assert.equal(ea.length, EMBED_B64_LEN);
  assert.ok(cosine(decodeEmbed(ea)!, decodeEmbed(encodeEmbed(b))!) > 0.9);
  assert.ok(Math.abs(cosine(decodeEmbed(ea)!, decodeEmbed(encodeEmbed(c))!)) < 0.15);
  assert.equal(decodeEmbed("not base64"), null);
  assert.equal(decodeEmbed(ea.slice(4)), null);
});

test("matches another account's earlier photo or its mirror, not your own, and only within the window", () => {
  const orig = vec(), mirror = vec();
  const P = (id: string, acct: string, ts: number, e: number[], m?: number[]) =>
    ({ action_id: id, account_id: acct, ts, photo_embed: encodeEmbed(e), photo_embed_mirror: m ? encodeEmbed(m) : null });
  const photos = [
    P("a1", "alice", 1, orig, mirror),
    P("a2", "alice", 2, near(orig, 0.3)),            // Alice's own next photo of the same cat: not a match
    P("b1", "bob", 3, near(orig, 0.3)),              // Bob posts an edited copy of Alice's photo
    P("c1", "cara", 4, vec(), near(orig, 0.3)),      // Cara posts a mirrored copy: her mirror matches Alice's photo
    P("d1", "dan", 5, vec()),                        // Dan's own photo
  ];
  const m = photoMatches(photos, new Set(["a2", "b1", "c1", "d1"]));
  assert.deepEqual([...m.keys()].sort(), ["b1", "c1"]);
  assert.equal(m.get("b1")!.match_id, "a1");
  assert.equal(m.get("c1")!.match_id, "a1");
  // outside the window (only the last photo is compared) Bob's copy is no longer caught
  const spaced = [photos[0], P("e1", "eve", 2, vec()), photos[2]];
  assert.equal(photoMatches(spaced, new Set(["b1"]), 2).size, 1);
  assert.equal(photoMatches(spaced, new Set(["b1"]), 1).size, 0);
});

let server: Server, base = "";
before(async () => {
  await seed(["--no-history"]);
  server = createServer((req, res) => handleApi(req, res));
  await new Promise<void>((r) => server.listen(0, () => r()));
  base = `http://127.0.0.1:${(server.address() as any).port}`;
});
after(() => server.close());

async function client(ip: string, email: string, nickname: string) {
  const jar: Record<string, string> = {}, device = `dev${email.length}${ip.replace(/\./g, "")}`;
  const call = async (path: string, body?: any, headers: Record<string, string> = {}) => {
    const r = await fetch(base + path, {
      method: body === undefined ? "GET" : "POST",
      headers: { "Content-Type": "application/json", "User-Agent": "Mozilla/5.0 (Linux; Android 14; Pixel 8) Mobile",
        "X-Forwarded-For": ip, Cookie: Object.entries(jar).map(([k, v]) => `${k}=${v}`).join("; "), ...headers },
      body: body === undefined ? undefined : JSON.stringify({ ...body, hints: { device_id: device, touch: true } }),
    });
    for (const c of r.headers.getSetCookie()) { const [kv] = c.split(";"); const i = kv.indexOf("="); jar[kv.slice(0, i)] = kv.slice(i + 1); }
    return { status: r.status, json: await r.json().catch(() => null) };
  };
  const s = await call("/api/auth/start", { email });
  await call("/api/auth/verify", { email, code: s.json.demo_code, nickname, shelter_id: "kampung-meow" });
  return call;
}
const exifNow = () => new Date(Date.now() + 7 * 3600_000).toISOString().slice(0, 19).replace("T", " ").replace(/-/g, ":");
const THUMB = "data:image/jpeg;base64," + "A".repeat(200);

test("a copy that the hash misses is sent to review, never rejected for the match alone", async () => {
  const cat = vec();
  const owner = await client("60.50.2.10", "owner@example.my", "Owner");
  const copier = await client("60.50.3.20", "copier@example.my", "Copier");
  const other = await client("60.50.4.30", "other@example.my", "Other");
  const post = (call: any, hash: string, e: number[]) => call("/api/moment",
    { photo_hash: hash, exif_time: exifNow(), pet_prob: 0.95, thumb: THUMB, photo_embed: encodeEmbed(e), photo_embed_mirror: encodeEmbed(vec()) });
  assert.equal((await post(owner, "0f0f0f0f0f0f0f0f", cat)).status, 200);
  // hashes far apart, so the basic duplicate check passes both
  assert.equal((await post(copier, "f0f0f0f0f0f0f0f0", near(cat, 0.3))).status, 200);
  assert.equal((await post(other, "3c3c3c3c3c3c3c3c", vec())).status, 200);
  const stored = await q<any>(`select count(*) n from actions where photo_embed is not null`);
  assert.equal(Number(stored[0].n), 3);

  const r = await owner("/api/admin/settle", { demo_now: true }, { "x-admin-key": "demo-admin" });
  assert.equal(r.status, 200, JSON.stringify(r.json));
  const rows = await q<any>(`select ac.nickname, s.decision, s.signals from settlements s join accounts ac on ac.id = s.account_id
                             where ac.nickname in ('Owner', 'Copier', 'Other')`);
  const by = Object.fromEntries(rows.map((x) => [x.nickname, { decision: x.decision, signals: JSON.parse(x.signals) }]));
  assert.ok(by.Copier.signals.includes("photo_match_review"), JSON.stringify(by));
  assert.ok(by.Copier.decision === "hold" || by.Copier.decision === "reject");
  assert.ok(!by.Owner.signals.includes("photo_match_review"));
  assert.ok(!by.Other.signals.includes("photo_match_review"));
  const me = await copier("/api/me");
  assert.equal(me.json.days[0].status, "held");
  assert.ok(me.json.days[0].reasons.some((x: string) => x.includes("looks like someone else")));
});
