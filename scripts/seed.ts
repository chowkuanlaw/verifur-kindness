// Seeds the database with the fictional demo challenge, shelters and pets, and (unless --no-history)
// three weeks of SIMULATED history from the attack simulator, so the dashboards show real decisions.
//
//   npm run seed                    # local embedded database (.data/pglite)
//   DATABASE_URL=... npm run seed   # Neon / Postgres
//   npm run seed -- --reset         # wipe everything first
import { gunzipSync } from "node:zlib";
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { randomBytes } from "node:crypto";
import { batchInsert, migrate, q } from "../server/db.js";
import { DEMO_CHALLENGE, DEMO_PETS, DEMO_SHELTERS } from "../server/demo.js";
import { getChallenge, settle } from "../server/settle.js";
import { DAY_MS, MYT_OFFSET_MS } from "../server/engine/types.js";

import { pathToFileURL } from "node:url";

let args = new Set(process.argv.slice(2));
const HISTORY_DAYS = 21;

const NAMES = ["Aisyah", "Wei Jie", "Priya", "Hafiz", "Mei Ling", "Arjun", "Nurul", "Jason", "Siti", "Kumar", "Farah", "Daniel",
  "Hui Min", "Amir", "Kavitha", "Zul", "Grace", "Irfan", "Yasmin", "Ken", "Liyana", "Ravi", "Sofia", "Hakim"];

export async function seed(flags: string[] = []): Promise<string[]> {
  const log: string[] = [];
  const say = (...xs: unknown[]) => { const line = xs.join(" "); log.push(line); console.log(line); };
  args = new Set(flags);
  if (args.has("--reset")) {
    for (const t of ["releases", "care_updates", "ledger", "settlements", "opens", "actions", "login_codes", "accounts", "devices", "networks", "pets", "shelters", "challenges"])
      await q(`drop table if exists ${t} cascade`);
    say("Reset: dropped all tables");
  }
  await migrate(args.has("--reset"));

  // Malaysia-time "today"; the challenge started HISTORY_DAYS ago so it is mid-way through.
  const todayMyt = Math.floor((Date.now() + MYT_OFFSET_MS) / DAY_MS) * DAY_MS;
  const startMyt = todayMyt - (args.has("--no-history") ? 0 : HISTORY_DAYS) * DAY_MS;
  const iso = (ms: number) => new Date(ms).toISOString().slice(0, 10);
  await q(`insert into challenges (id, name, sponsor_name, sponsor_blurb, budget_rm, start_date, end_date) values ($1,$2,$3,$4,$5,$6,$7)
           on conflict (id) do nothing`,
    [DEMO_CHALLENGE.id, DEMO_CHALLENGE.name, DEMO_CHALLENGE.sponsor_name, DEMO_CHALLENGE.sponsor_blurb, DEMO_CHALLENGE.budget_rm,
     iso(startMyt), iso(startMyt + 42 * DAY_MS)]);
  await batchInsert("shelters", ["id", "name", "state", "lat", "lng", "blurb", "qr_secret"],
    DEMO_SHELTERS.map((s) => [s.id, s.name, s.state, s.lat, s.lng, s.blurb, randomBytes(18).toString("base64url")]));
  await batchInsert("pets", ["id", "shelter_id", "name", "species", "age_text", "blurb", "colour"],
    DEMO_PETS.map((p) => [p.id, p.shelter_id, p.name, p.species, p.age_text, p.blurb, p.colour]));
  const c = await getChallenge(DEMO_CHALLENGE.id);
  say(`Challenge ${c.name}: ${c.start_date} to ${c.end_date}`);

  if (!args.has("--no-history")) {
    // Next to this file locally; under the project root on Vercel (included via vercel.json).
    const here = fileURLToPath(new URL("./seed_history.json.gz", import.meta.url));
    const path = existsSync(here) ? here : join(process.cwd(), "scripts", "seed_history.json.gz");
    const sim = JSON.parse(gunzipSync(readFileSync(path)).toString());
    const shift = startMyt - sim.t0;                                   // simulated day 0 -> challenge day 0
    const toUtc = (simMs: number) => new Date(simMs + shift - MYT_OFFSET_MS);
    let r = 1;
    const rand = () => ((r = (r * 1103515245 + 12345) % 2147483648) / 2147483648);
    const pick = <T>(xs: T[]) => xs[Math.floor(rand() * xs.length)];
    const shelterOf = new Map<string, string>();
    await batchInsert("accounts", ["id", "nickname", "shelter_id", "is_seed", "seed_label", "seed_traits", "created_at"],
      sim.accounts.map((a: any, i: number) => {
        const sh = pick(DEMO_SHELTERS).id;
        shelterOf.set(a.account_id, sh);
        return [`sim_${a.account_id}`, `${pick(NAMES)} ${100 + i}`, sh, true, a.label, a.traits ?? "", new Date(startMyt - MYT_OFFSET_MS)];
      }));
    await batchInsert("devices", ["id", "device_type"], Object.entries(sim.devices).map(([k, v]) => [`sim_${k}`, v]));
    await batchInsert("networks", ["id", "net_type"], Object.entries(sim.nets).map(([k, v]) => [`sim_${k}`, v]));
    const acts = sim.actions.filter((a: any) => a.ts + shift < todayMyt);
    await batchInsert("actions", ["id", "challenge_id", "account_id", "ts", "action_type", "device_id", "net_id", "shelter_id", "pet_id",
      "photo_hash", "photo_age_h", "exif_missing", "pet_prob", "quiz_mean_ms", "quiz_sd_ms", "qr_ok", "distance_km", "is_fraud"],
      acts.map((a: any) => {
        const pet = a.action_type === "share_pet" ? pick(DEMO_PETS) : null;
        const sh = pet ? pet.shelter_id : a.action_type === "shelter_visit" ? pick(DEMO_SHELTERS).id : shelterOf.get(a.account_id);
        return [`sim_${a.action_id}`, c.id, `sim_${a.account_id}`, toUtc(a.ts), a.action_type, `sim_${a.device_id}`, `sim_${a.net_id}`,
          sh, pet?.id ?? null, a.photo_hash, a.photo_age_h, a.exif_missing, a.pet_prob, a.quiz_mean_ms, a.quiz_sd_ms, a.qr_ok, a.distance_km, a.is_fraud];
      }));
    const kept = new Set(acts.map((a: any) => a.action_id));
    const opens = sim.opens.filter((o: any) => kept.has(o.share_id) && o.ts + shift < Date.now() + MYT_OFFSET_MS);
    await batchInsert("opens", ["id", "share_id", "ts", "device_id", "net_id"],
      opens.map((o: any, i: number) => [`sim_o${i}`, `sim_${o.share_id}`, toUtc(o.ts), `sim_${o.device_id}`, `sim_${o.net_id}`]));
    say(`Simulated history: ${sim.accounts.length} accounts, ${acts.length} actions, ${opens.length} link opens`);
    const t = Date.now();
    const res = await settle(c);
    say(`Settled ${res.settled} account-days up to day ${res.due_up_to_day} in ${((Date.now() - t) / 1000).toFixed(1)} s:`,
      `${res.paid} paid, ${res.held} held, ${res.rejected} rejected, RM${res.paid_rm.toFixed(2)} to shelters`);
  }
  return log;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  seed(process.argv.slice(2)).then(() => process.exit(0), (e) => { console.error(e); process.exit(1); });
}
