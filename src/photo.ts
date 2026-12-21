// Photo checks that run on the phone: cat-or-dog check, a perceptual hash for duplicate detection,
// the time the photo was taken (EXIF), and a small preview. The full photo never leaves the device.
import exifr from "exifr";
import { plainKind, type PlainKind } from "./plain";
import { encodeEmbed } from "../shared/photomatch";

export async function loadImage(file: File): Promise<ImageBitmap> {
  return createImageBitmap(file, { imageOrientation: "from-image" });
}

function canvas(w: number, h: number) {
  const c = document.createElement("canvas");
  c.width = w; c.height = h;
  return [c, c.getContext("2d", { willReadFrequently: true })!] as const;
}

/** 64-bit difference hash: shrink to 9x8 grey, compare each pixel with its right neighbour.
 *  With mirror = true it hashes the mirror image, so a flipped copy of an earlier photo is caught too. */
export function dHash(img: ImageBitmap, mirror = false): string {
  const [, ctx] = canvas(9, 8);
  ctx.imageSmoothingQuality = "high";
  if (mirror) { ctx.translate(9, 0); ctx.scale(-1, 1); }
  ctx.drawImage(img, 0, 0, 9, 8);
  const d = ctx.getImageData(0, 0, 9, 8).data;
  const grey = (x: number, y: number) => { const i = (y * 9 + x) * 4; return 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2]; };
  let hi = 0, lo = 0;
  for (let y = 0; y < 8; y++) for (let x = 0; x < 8; x++) {
    const bit = grey(x, y) > grey(x + 1, y) ? 1 : 0;
    const k = y * 8 + x;
    if (k < 32) hi = (hi << 1) | bit; else lo = (lo << 1) | bit;
  }
  return (hi >>> 0).toString(16).padStart(8, "0") + (lo >>> 0).toString(16).padStart(8, "0");
}

/** A small JPEG preview for the shelter feed (about 20-40 KB). */
export function thumbnail(img: ImageBitmap, max = 360): string {
  const s = Math.min(1, max / Math.max(img.width, img.height));
  const [c, ctx] = canvas(Math.round(img.width * s), Math.round(img.height * s));
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(img, 0, 0, c.width, c.height);
  for (const qual of [0.75, 0.6, 0.45]) {
    const url = c.toDataURL("image/jpeg", qual);
    if (url.length < 110_000) return url;
  }
  return c.toDataURL("image/jpeg", 0.35);
}

/** "YYYY:MM:DD HH:MM:SS" from the camera, or null when the photo has no camera time. */
export async function exifTime(file: File): Promise<string | null> {
  try {
    const t = await exifr.parse(file, { pick: ["DateTimeOriginal", "CreateDate"], reviveValues: false });
    const v = t?.DateTimeOriginal ?? t?.CreateDate;
    return typeof v === "string" && /^\d{4}:\d{2}:\d{2} \d{2}:\d{2}:\d{2}/.test(v) ? v.slice(0, 19) : null;
  } catch { return null; }
}

// ---------------------------------------------------------------- cat-or-dog check (ONNX, in the browser)
interface PetCheckCard { file: string; input_size: number; threshold: number; version?: string; embed?: { output: string; dims: number } }
let petCard: PetCheckCard | null | undefined;
let session: any = null;

export async function petCheckAvailable(): Promise<boolean> {
  if (petCard === undefined) {
    try {
      const r = await fetch("/models/petcheck.json", { cache: "no-cache" });   // /models/ is cached as immutable, so always revalidate the card
      petCard = r.ok ? ((await r.json()) as PetCheckCard) : null;
    } catch { petCard = null; }
  }
  return petCard !== null;
}

/** The model's calibrated pass mark (from petcheck.json); null when the model is not installed. */
export async function petThreshold(): Promise<number | null> {
  return (await petCheckAvailable()) && petCard ? petCard.threshold : null;
}

/** "blank" for a flat colour or smooth fill, "noise" for random pixels, null for a real photo. */
export function plainPhoto(img: ImageBitmap): PlainKind | null {
  const n = 64;
  const [, ctx] = canvas(n, n);
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(img, 0, 0, n, n);
  return plainKind(ctx.getImageData(0, 0, n, n).data, n);
}

/** Probability (0..1) that the photo shows a cat or dog; null when the model is not installed. */
export async function petProbability(img: ImageBitmap): Promise<number | null> {
  return (await petCheck(img)).prob;
}

export interface PetCheckResult { prob: number | null; embed: string | null; embed_mirror: string | null }

/** The pet check, plus the photo's image features and its mirror's (for the photo-match review) when the model has them. */
export async function petCheck(img: ImageBitmap): Promise<PetCheckResult> {
  if (!(await petCheckAvailable()) || !petCard) return { prob: null, embed: null, embed_mirror: null };
  const ort = await import("onnxruntime-web");
  if (import.meta.env.PROD) ort.env.wasm.wasmPaths = "/ort/";
  if (!session) session = await ort.InferenceSession.create(`/models/${petCard.file}?v=${petCard.version ?? petCard.threshold}`, { executionProviders: ["wasm"] });   // new model, new URL
  const size = petCard.input_size;
  const withEmbed = !!petCard.embed && session.outputNames.includes(petCard.embed.output);
  const n = withEmbed ? 2 : 1, plane = size * size, x = new Float32Array(n * 3 * plane);
  for (let k = 0; k < n; k++) {   // k = 1 is the mirror image
    const [, ctx] = canvas(size, size);
    ctx.fillStyle = "#000"; ctx.fillRect(0, 0, size, size);
    const s = Math.max(img.width, img.height), dw = (img.width / s) * size, dh = (img.height / s) * size;
    ctx.imageSmoothingQuality = "high";
    if (k === 1) { ctx.translate(size, 0); ctx.scale(-1, 1); }
    ctx.drawImage(img, (size - dw) / 2, (size - dh) / 2, dw, dh);
    const { data } = ctx.getImageData(0, 0, size, size);
    const o = k * 3 * plane;
    for (let i = 0; i < plane; i++) { x[o + i] = data[i * 4] / 255; x[o + plane + i] = data[i * 4 + 1] / 255; x[o + 2 * plane + i] = data[i * 4 + 2] / 255; }
  }
  const out = await session.run({ image: new ort.Tensor("float32", x, [n, 3, size, size]) });
  const prob = Number(out.pet.data[0]);
  if (!withEmbed) return { prob, embed: null, embed_mirror: null };
  const e = out[petCard.embed!.output].data as Float32Array, d = petCard.embed!.dims;
  return { prob, embed: encodeEmbed(e.subarray(0, d)), embed_mirror: encodeEmbed(e.subarray(d, 2 * d)) };
}
