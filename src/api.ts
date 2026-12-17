// Talking to the server. Every action carries light device hints for the fraud features.

const DEV_KEY = "vf_device_id";

export function deviceId(): string {
  let id = localStorage.getItem(DEV_KEY);
  if (!id) {
    const b = crypto.getRandomValues(new Uint8Array(12));
    id = btoa(String.fromCharCode(...b)).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
    localStorage.setItem(DEV_KEY, id);
  }
  return id;
}

let renderer: string | null = null;
function gpuRenderer(): string {
  if (renderer !== null) return renderer;
  try {
    const gl = document.createElement("canvas").getContext("webgl");
    const ext = gl?.getExtension("WEBGL_debug_renderer_info");
    renderer = ext && gl ? String(gl.getParameter(ext.UNMASKED_RENDERER_WEBGL)) : "";
  } catch { renderer = ""; }
  return renderer;
}

export function hints() {
  return { device_id: deviceId(), webdriver: !!navigator.webdriver, renderer: gpuRenderer(), touch: "ontouchstart" in window };
}

export class ApiError extends Error { constructor(public status: number, msg: string) { super(msg); } }

export async function api<T = any>(path: string, body?: Record<string, unknown>, headers: Record<string, string> = {}): Promise<T> {
  const r = await fetch(`/api/${path}`, body === undefined ? { headers } : {
    method: "POST", headers: { "Content-Type": "application/json", ...headers },
    body: JSON.stringify({ ...body, hints: hints() }),
  });
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new ApiError(r.status, j.error ?? "Something went wrong. Please try again.");
  return j as T;
}

export const rm = (x: number) => `RM${x.toLocaleString("en-MY", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
export const esc = (s: unknown) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]!);
export const fmtDate = (iso: string) => new Date(`${iso}T00:00:00`).toLocaleDateString("en-MY", { day: "numeric", month: "short" });
