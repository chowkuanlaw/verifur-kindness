// Small HTTP helpers that work both on Vercel (Node functions) and in the Vite dev server.
import type { IncomingMessage, ServerResponse } from "node:http";

export type Req = IncomingMessage & { body?: unknown };
export type Res = ServerResponse;

export class HttpError extends Error {
  constructor(public status: number, message: string) { super(message); }
}

export async function readJson<T = any>(req: Req): Promise<T> {
  if (req.body !== undefined && req.body !== null && typeof req.body === "object") return req.body as T;
  if (typeof req.body === "string") return (req.body ? JSON.parse(req.body) : {}) as T;
  const chunks: Buffer[] = [];
  let size = 0;
  for await (const c of req) {
    size += (c as Buffer).length;
    if (size > 400_000) throw new HttpError(413, "Request too large");
    chunks.push(c as Buffer);
  }
  const text = Buffer.concat(chunks).toString("utf8");
  try { return (text ? JSON.parse(text) : {}) as T; } catch { throw new HttpError(400, "Invalid JSON"); }
}

export function sendJson(res: Res, status: number, body: unknown, headers: Record<string, string | string[]> = {}) {
  res.statusCode = status;
  res.setHeader("Content-Type", "application/json; charset=utf-8");
  res.setHeader("Cache-Control", "no-store");
  for (const [k, v] of Object.entries(headers)) res.setHeader(k, v);
  res.end(JSON.stringify(body));
}

export function sendHtml(res: Res, status: number, html: string, headers: Record<string, string | string[]> = {}) {
  res.statusCode = status;
  res.setHeader("Content-Type", "text/html; charset=utf-8");
  res.setHeader("Cache-Control", "no-store");
  for (const [k, v] of Object.entries(headers)) res.setHeader(k, v);
  res.end(html);
}

export function cookies(req: Req): Record<string, string> {
  const out: Record<string, string> = {};
  for (const part of (req.headers.cookie ?? "").split(";")) {
    const i = part.indexOf("=");
    if (i > 0) out[part.slice(0, i).trim()] = decodeURIComponent(part.slice(i + 1).trim());
  }
  return out;
}

export function setCookie(name: string, value: string, maxAgeS: number, httpOnly = true): string {
  const secure = process.env.VERCEL ? "; Secure" : "";
  return `${name}=${encodeURIComponent(value)}; Path=/; Max-Age=${maxAgeS}; SameSite=Lax${httpOnly ? "; HttpOnly" : ""}${secure}`;
}

export function clientIp(req: Req): string {
  const fwd = String(req.headers["x-forwarded-for"] ?? "").split(",")[0].trim();
  return fwd || req.socket?.remoteAddress || "0.0.0.0";
}

export const escapeHtml = (s: string) =>
  s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]!);
