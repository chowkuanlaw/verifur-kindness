// Staged release against care-update photos: the decision rule and the API flow on an in-memory database.
process.env.VERIFUR_DB_DIR = "memory";
process.env.DEMO_MODE = "1";
import { test, before, after } from "node:test";
import assert from "node:assert/strict";
import { createServer, type Server } from "node:http";
import { encodeEmbed, decodeEmbed } from "../shared/photomatch";
import { careDecision, CARE_SAME_PET_MAX_DIST } from "../shared/carecheck";
import { handleApi } from "../server/api";
import { seed } from "../scripts/seed";
import { q } from "../server/db";

let seedN = 7;
const rand = () => { seedN = (seedN * 16807) % 2147483647; return seedN / 2147483647; };
const gauss = () => Math.sqrt(-2 * Math.log(rand() + 1e-12)) * Math.cos(2 * Math.PI * rand());
const vec = () => Array.from({ length: 1024 }, gauss);
const near = (v: number[], noise: number) => v.map((x) => x + noise * gauss());
const E = (v: number[]) => decodeEmbed(encodeEmbed(v))!;

test("care decision: copies, other pets and unclear photos go to a person; a new photo of the same pet is released", () => {
  const pet = vec(), other = vec();
  const ref = E(pet);
  // a new photo of the same pet: clearly not a copy, still close (noise chosen to land between the two levels)
  const fresh = E(near(pet, 0.8));
  const d = careDecision(fresh, null, 0.9, 0.5, [ref], [ref]);
  assert.ok(d.same_pet_dist! > 0.21 && d.same_pet_dist! <= CARE_SAME_PET_MAX_DIST, `same-pet distance ${d.same_pet_dist}`);
  assert.equal(d.status, "released");
  assert.equal(careDecision(E(near(pet, 0.05)), null, 0.9, 0.5, [ref], [ref]).reason, "This photo matches an earlier photo");
  assert.equal(careDecision(E(other), null, 0.9, 0.5, [ref], [ref]).reason, "This doesn't look like the same pet as before");
  assert.equal(careDecision(fresh, null, 0.2, 0.5, [ref], [ref]).reason, "This photo doesn't look like a cat or dog");
  assert.equal(careDecision(fresh, null, 0.9, 0.5, [], []).status, "review", "first care photo goes to a person once");
  assert.equal(careDecision(null, null, 0.9, 0.5, [], []).status, "review");
});

let server: Server, base = "";
before(async () => {
  await seed(["--no-history"]);
  server = createServer((req, res) => handleApi(req, res));
  await new Promise<void>((r) => server.listen(0, () => r()));
  base = `http://127.0.0.1:${(server.address() as any).port}`;
});
after(() => server.close());

const call = async (path: string, body?: any, admin = true) => {
  const r = await fetch(base + path, { method: body === undefined ? "GET" : "POST",
    headers: { "Content-Type": "application/json", ...(admin ? { "x-admin-key": "demo-admin" } : {}) },
    body: body === undefined ? undefined : JSON.stringify(body) });
  return { status: r.status, json: await r.json() };
};
const THUMB = "data:image/jpeg;base64," + "A".repeat(200);

test("care updates release a shelter's earned money in stages", async () => {
  const pet = (await q<any>(`select * from pets order by name limit 1`))[0];
  const ch = (await q<any>(`select * from challenges limit 1`))[0];
  const acct = (await q<any>(`insert into accounts (id, nickname, shelter_id) values ('acc_care', 'Tester', $1) returning id`, [pet.shelter_id]))[0];
  const earn = async (rm: number, id: string) => q(`insert into ledger (id, challenge_id, shelter_id, account_id, day, kind, amount_rm)
                                                     values ($1,$2,$3,$4,0,'verified_payout',$5)`, [id, ch.id, pet.shelter_id, acct.id, rm]);
  await earn(12.5, "led_a");
  assert.equal((await call("/api/admin/care", { pet_id: pet.id, thumb: THUMB }, false)).status, 403, "needs the key");

  const look = vec();
  const first = await call("/api/admin/care", { pet_id: pet.id, thumb: THUMB, pet_prob: 0.95, photo_embed: encodeEmbed(look) });
  assert.equal(first.status, 200, JSON.stringify(first.json));
  assert.equal(first.json.status, "review");
  assert.equal(first.json.released_rm, 0);
  let sh = await call(`/api/shelter?id=${pet.shelter_id}`, undefined, false);
  assert.equal(sh.json.money.waiting_rm, 12.5);

  const ok = await call("/api/admin/care-review", { id: first.json.id, approve: true });
  assert.equal(ok.json.released_rm, 12.5);
  sh = await call(`/api/shelter?id=${pet.shelter_id}`, undefined, false);
  assert.equal(sh.json.money.waiting_rm, 0);
  assert.equal(sh.json.money.released_rm, 12.5);

  // next stage: more money earned, a new photo of the same pet is released without a person
  await earn(7.25, "led_b");
  const second = await call("/api/admin/care", { pet_id: pet.id, thumb: THUMB, pet_prob: 0.9, photo_embed: encodeEmbed(near(look, 0.8)) });
  assert.equal(second.json.status, "released", JSON.stringify(second.json));
  assert.equal(second.json.released_rm, 7.25);

  // a copy of the earlier photo waits for a person, and declining it releases nothing
  await earn(3, "led_c");
  const copy = await call("/api/admin/care", { pet_id: pet.id, thumb: THUMB, pet_prob: 0.9, photo_embed: encodeEmbed(near(look, 0.05)) });
  assert.equal(copy.json.status, "review");
  const no = await call("/api/admin/care-review", { id: copy.json.id, approve: false });
  assert.equal(no.json.released_rm, 0);
  const sp = await call("/api/sponsor", undefined, false);
  assert.equal(sp.json.money.waiting_for_care_update_rm, 3);
  assert.equal(sp.json.money.released_after_care_rm, 19.75);
  assert.ok(!sp.json.care_updates.some((u: any) => u.status === "declined"));
});
