// Staged release of shelters' earned money against care-update photos (see shared/carecheck.ts).
import { one, q } from "./db.js";
import { HttpError } from "./http.js";
import { newId } from "./identity.js";
import { PETCHECK_THRESHOLD } from "./engine/petcheck.js";
import { careDecision, type CareDecision } from "../shared/carecheck.js";
import { decodeEmbed } from "../shared/photomatch.js";
import type { Challenge } from "./settle.js";

const round2 = (x: number) => Math.round(x * 100) / 100;

/** Money a shelter has earned from verified kindness, and how much of it has been released.
 *  Ledger rows from the simulated demo history count as released already (they predate staged release). */
export async function shelterMoney(c: Challenge, shelterId?: string) {
  const args = shelterId ? [c.id, shelterId] : [c.id];
  const w = shelterId ? "and l.shelter_id = $2" : "";
  const earned = await q<any>(`select l.shelter_id, sum(l.amount_rm) s, sum(case when a.is_seed then l.amount_rm else 0 end) seed
                               from ledger l left join accounts a on a.id = l.account_id
                               where l.challenge_id = $1 ${w} group by l.shelter_id`, args);
  const rel = await q<any>(`select shelter_id, sum(amount_rm) s from releases where challenge_id = $1
                            ${shelterId ? "and shelter_id = $2" : ""} group by shelter_id`, args);
  const relBy = new Map(rel.map((r) => [r.shelter_id, Number(r.s)]));
  const out = new Map<string, { earned_rm: number; released_rm: number; waiting_rm: number }>();
  for (const r of earned) {
    const released = Number(r.seed) + (relBy.get(r.shelter_id) ?? 0);
    out.set(r.shelter_id, { earned_rm: round2(Number(r.s)), released_rm: round2(released), waiting_rm: round2(Math.max(0, Number(r.s) - released)) });
  }
  return out;
}

/** Release everything the shelter has earned and not yet received, against one care update. */
async function release(c: Challenge, shelterId: string, careId: string): Promise<number> {
  const m = (await shelterMoney(c, shelterId)).get(shelterId);
  const amount = round2(m?.waiting_rm ?? 0);
  await q(`insert into releases (id, challenge_id, shelter_id, care_update_id, amount_rm) values ($1,$2,$3,$4,$5)`,
    [newId("rel"), c.id, shelterId, careId, amount]);
  return amount;
}

export interface CareInput { pet_id: string; photo_embed?: string; photo_embed_mirror?: string; pet_prob?: number; thumb?: string; caption?: string }

/** A shelter posts a care-update photo of one of its pets. Returns the decision and any money released. */
export async function postCareUpdate(c: Challenge, b: CareInput): Promise<CareDecision & { id: string; released_rm: number }> {
  const pet = await one<any>(`select * from pets where id = $1`, [b.pet_id]);
  if (!pet) throw new HttpError(400, "Pick one of the shelter's pets.");
  const thumb = String(b.thumb ?? "");
  if (!thumb.startsWith("data:image/jpeg;base64,") || thumb.length > 120_000) throw new HttpError(400, "Photo preview is missing or too large.");
  const e = decodeEmbed(String(b.photo_embed ?? "")), m = e ? decodeEmbed(String(b.photo_embed_mirror ?? "")) : null;
  const prob = typeof b.pet_prob === "number" && b.pet_prob >= 0 && b.pet_prob <= 1 ? b.pet_prob : null;
  // Copy check against every earlier photo (pet moments and care updates); same-pet check against this pet's accepted care photos.
  const earlierRows = await q<any>(`select photo_embed from actions where challenge_id = $1 and action_type = 'pet_moment' and photo_embed is not null
                                    union all select photo_embed from care_updates where challenge_id = $1 and photo_embed is not null`, [c.id]);
  const refRows = await q<any>(`select photo_embed from care_updates where challenge_id = $1 and pet_id = $2
                                and status in ('released','approved') and photo_embed is not null`, [c.id, pet.id]);
  const dec = (rows: any[]) => rows.map((r) => decodeEmbed(r.photo_embed)).filter((x): x is Int8Array => x !== null);
  const d = careDecision(e, m, prob, PETCHECK_THRESHOLD, dec(earlierRows), dec(refRows));
  const id = newId("care");
  await q(`insert into care_updates (id, challenge_id, shelter_id, pet_id, photo_embed, photo_embed_mirror, pet_prob, thumb, caption,
           copy_dist, same_pet_dist, status, reason) values ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13)`,
    [id, c.id, pet.shelter_id, pet.id, e ? b.photo_embed : null, m ? b.photo_embed_mirror : null, prob, thumb,
     String(b.caption ?? "").slice(0, 140), d.copy_dist, d.same_pet_dist, d.status, d.reason]);
  const released_rm = d.status === "released" ? await release(c, pet.shelter_id, id) : 0;
  return { ...d, id, released_rm };
}

/** A person approves or declines a care update that was sent to review. Approving releases the waiting money. */
export async function reviewCareUpdate(c: Challenge, id: string, approve: boolean, note: string): Promise<number> {
  const u = await one<any>(`select * from care_updates where id = $1 and challenge_id = $2`, [id, c.id]);
  if (!u || u.status !== "review") throw new HttpError(400, "That care update is not waiting for review.");
  await q(`update care_updates set status = $2, reviewer_note = $3, reviewed_at = now() where id = $1`,
    [id, approve ? "approved" : "declined", note.slice(0, 500)]);
  return approve ? release(c, u.shelter_id, id) : 0;
}

/** Recent care updates, without the image features (thumbnails only). */
export async function careUpdates(c: Challenge, opts: { shelterId?: string; status?: string; limit?: number } = {}) {
  const args: unknown[] = [c.id];
  let w = "";
  if (opts.shelterId) { args.push(opts.shelterId); w += ` and u.shelter_id = $${args.length}`; }
  if (opts.status) { args.push(opts.status); w += ` and u.status = $${args.length}`; }
  const rows = await q<any>(`select u.id, u.ts, u.pet_id, p.name as pet, u.shelter_id, sh.name as shelter, u.thumb, u.caption, u.status, u.reason,
                              u.copy_dist, u.same_pet_dist, (select coalesce(sum(r.amount_rm),0) from releases r where r.care_update_id = u.id) released
                             from care_updates u join pets p on p.id = u.pet_id join shelters sh on sh.id = u.shelter_id
                             where u.challenge_id = $1 ${w} order by u.ts desc limit ${Math.min(opts.limit ?? 24, 100)}`, args);
  return rows.map((r) => ({ id: r.id, ts: r.ts, pet_id: r.pet_id, pet: r.pet, shelter_id: r.shelter_id, shelter: r.shelter, thumb: r.thumb,
    caption: r.caption, status: r.status, reason: r.reason, released_rm: round2(Number(r.released)),
    copy_dist: r.copy_dist === null ? null : Number(r.copy_dist), same_pet_dist: r.same_pet_dist === null ? null : Number(r.same_pet_dist) }));
}
