// Staged release of a shelter's earned money against care-update photos.
// A shelter posts a new photo of a funded pet; the money earned since the last release is released when the photo
//   1. passes the on-phone cat-or-dog check,
//   2. is not a copy of any earlier photo (the photo-match level), and
//   3. looks like the same animal as that pet's earlier care photos (distance at most CARE_SAME_PET_MAX_DIST).
// Anything else goes to a person, who can approve or decline it. The model never declines on its own.
import { cosine, PHOTO_MATCH_MAX_DIST } from "./photomatch.js";

// Set on real PetFinder.my photos (private notebook verifur-gap-private): the largest level that released at most 5%
// of another pet's photos from the same rescuer on half A of rescuers. On the unseen half B it released 36% of genuine
// update photos automatically (dogs 38%, cats 34%) and 3.4% of same-rescuer wrong pets; the rest go to a person.
export const CARE_SAME_PET_MAX_DIST = 0.44;

export type CareStatus = "released" | "review";
export interface CareDecision { status: CareStatus; reason: string; copy_dist: number | null; same_pet_dist: number | null }

const dist = (a: Int8Array, am: Int8Array | null, b: Int8Array) => 1 - Math.max(cosine(a, b), am ? cosine(am, b) : -1);
const nearest = (a: Int8Array, am: Int8Array | null, xs: Int8Array[]) =>
  xs.length ? Math.min(...xs.map((b) => dist(a, am, b))) : null;

/**
 * Decide one care update.
 * earlier: every earlier photo on the platform (pet moments and care updates), for the copy check.
 * petRefs: this pet's earlier care photos that were released or approved, for the same-pet check.
 */
export function careDecision(photo: Int8Array | null, mirror: Int8Array | null, petProb: number | null, passMark: number,
                             earlier: Int8Array[], petRefs: Int8Array[]): CareDecision {
  if (!photo) return { status: "review", reason: "The photo check could not run on this phone", copy_dist: null, same_pet_dist: null };
  const copy = nearest(photo, mirror, earlier);
  const same = nearest(photo, mirror, petRefs);
  const base = { copy_dist: copy, same_pet_dist: same };
  if (petProb === null || petProb < passMark) return { status: "review", reason: "This photo doesn't look like a cat or dog", ...base };
  if (copy !== null && copy <= PHOTO_MATCH_MAX_DIST) return { status: "review", reason: "This photo matches an earlier photo", ...base };
  if (same === null) return { status: "review", reason: "First care photo of this pet: a person checks it once", ...base };
  if (same > CARE_SAME_PET_MAX_DIST) return { status: "review", reason: "This doesn't look like the same pet as before", ...base };
  return { status: "released", reason: "New photo of the same pet", ...base };
}
