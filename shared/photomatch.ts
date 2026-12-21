// Image-feature photo match. The phone sends 1,024 image features of the photo and of its
// mirror image (the layer before the pet check's classifier), L2-normalised and rounded to whole numbers
// from -127 to 127, as base64. The server compares a new pet moment with the last 1,000 earlier photos from
// other accounts; a close match sends the day to a person to check, never straight to reject.
export const EMBED_DIMS = 1024;
export const EMBED_B64_LEN = 4 * Math.ceil(EMBED_DIMS / 3);   // 1,368 characters
export const PHOTO_MATCH_WINDOW = 1000;
// Cosine distance, recalibrated on real PetFinder.my photos prepared exactly as the app does (letterbox to 224,
// the shipped model's features, int8, mirror-aware, 1,000-photo window). Chosen on one half of rescuers as the
// largest level that sends at most 0.25% of honest photos to review; on the other half it sends 0.09% of honest
// photos to review (0.24 sent 0.80%) and still catches 90.9% of 12 kinds of edited copies (0.24 caught 91.9%).
export const PHOTO_MATCH_MAX_DIST = 0.21;

export function encodeEmbed(v: ArrayLike<number>): string {
  let n = 0;
  for (let i = 0; i < v.length; i++) n += v[i] * v[i];
  n = Math.sqrt(n) || 1;
  const bytes = new Uint8Array(v.length);
  for (let i = 0; i < v.length; i++) bytes[i] = Math.max(-127, Math.min(127, Math.round((v[i] / n) * 127))) & 0xff;
  let s = "";
  for (const b of bytes) s += String.fromCharCode(b);
  return btoa(s);
}

export function decodeEmbed(b64: string): Int8Array | null {
  if (typeof b64 !== "string" || b64.length !== EMBED_B64_LEN || !/^[A-Za-z0-9+/]+={0,2}$/.test(b64)) return null;
  const s = atob(b64);
  if (s.length !== EMBED_DIMS) return null;
  const out = new Int8Array(EMBED_DIMS);
  for (let i = 0; i < EMBED_DIMS; i++) out[i] = (s.charCodeAt(i) << 24) >> 24;
  return out;
}

export function cosine(a: Int8Array, b: Int8Array): number {
  let ab = 0, aa = 0, bb = 0;
  for (let i = 0; i < a.length; i++) { ab += a[i] * b[i]; aa += a[i] * a[i]; bb += b[i] * b[i]; }
  return aa && bb ? ab / Math.sqrt(aa * bb) : 0;
}
