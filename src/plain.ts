// Catches photos that are not photos: a single flat colour, a smooth gradient, or random noise.
// The cat-and-dog model's own validation lets these through (its card lists flat colour and noise at 100%),
// so the app rejects them before the model runs. Pure function, so it is tested without a browser.

export type PlainKind = "blank" | "noise";

/** Grey contrast below this (0..255 scale) means one flat colour. */
export const PLAIN_MIN_SD = 6;
/** Neighbour difference / contrast below this means a smooth fill or gradient with no detail. */
export const PLAIN_MIN_DETAIL = 0.05;
/** Above this, neighbouring pixels are unrelated, which is what random noise looks like (about 1.1). */
export const PLAIN_MAX_DETAIL = 0.75;

/** rgba: a small square downscale of the photo (n x n, 4 bytes per pixel). */
export function plainKind(rgba: ArrayLike<number>, n: number): PlainKind | null {
  const g = new Float64Array(n * n);
  let sum = 0;
  for (let i = 0; i < n * n; i++) {
    g[i] = 0.299 * rgba[i * 4] + 0.587 * rgba[i * 4 + 1] + 0.114 * rgba[i * 4 + 2];
    sum += g[i];
  }
  const mean = sum / (n * n);
  let v = 0;
  for (let i = 0; i < n * n; i++) v += (g[i] - mean) ** 2;
  const sd = Math.sqrt(v / (n * n));
  if (sd < 0.5) return "blank";
  let dx = 0, dy = 0;
  for (let y = 0; y < n; y++) for (let x = 0; x < n - 1; x++) dx += Math.abs(g[y * n + x + 1] - g[y * n + x]);
  for (let y = 0; y < n - 1; y++) for (let x = 0; x < n; x++) dy += Math.abs(g[(y + 1) * n + x] - g[y * n + x]);
  const detail = (dx / (n * (n - 1)) + dy / (n * (n - 1))) / 2 / sd;
  // Noise first: shrinking a noise image averages it towards one grey, so its contrast is low too.
  if (detail > PLAIN_MAX_DETAIL) return "noise";
  if (sd < PLAIN_MIN_SD || detail < PLAIN_MIN_DETAIL) return "blank";
  return null;
}
