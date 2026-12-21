// Sends a pet moment to review when it looks like another account's recent photo.
import { cosine, decodeEmbed, PHOTO_MATCH_MAX_DIST, PHOTO_MATCH_WINDOW } from "../../shared/photomatch.js";

export interface EmbedPhoto { action_id: string; account_id: string; ts: number; photo_embed?: string | null; photo_embed_mirror?: string | null }
export interface PhotoMatch { action_id: string; match_id: string; dist: number }

/**
 * For each photo in `check` (action ids), compare it (and its mirror) with the last `window` earlier photos
 * in `photos` and keep the closest one from another account, if it is within `maxDist` (1 - cosine).
 */
export function photoMatches(photos: EmbedPhoto[], check: Set<string>, window = PHOTO_MATCH_WINDOW,
                             maxDist = PHOTO_MATCH_MAX_DIST): Map<string, PhotoMatch> {
  const withEmb = photos
    .map((p) => ({ p, e: decodeEmbed(p.photo_embed ?? ""), m: decodeEmbed(p.photo_embed_mirror ?? "") }))
    .filter((x) => x.e !== null)
    .sort((a, b) => a.p.ts - b.p.ts || (a.p.action_id < b.p.action_id ? -1 : 1));
  const out = new Map<string, PhotoMatch>();
  withEmb.forEach((x, i) => {
    if (!check.has(x.p.action_id)) return;
    let best: PhotoMatch | null = null;
    for (let j = Math.max(0, i - window); j < i; j++) {
      const y = withEmb[j];
      if (y.p.account_id === x.p.account_id) continue;
      const sim = Math.max(cosine(x.e!, y.e!), x.m ? cosine(x.m, y.e!) : -1);
      const dist = 1 - sim;
      if (dist <= maxDist && (!best || dist < best.dist)) best = { action_id: x.p.action_id, match_id: y.p.action_id, dist };
    }
    if (best) out.set(x.p.action_id, best);
  });
  return out;
}
