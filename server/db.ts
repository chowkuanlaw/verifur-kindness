// Database access. Uses Neon (serverless Postgres) when DATABASE_URL is set, otherwise an
// embedded Postgres (PGlite) stored in .data/ for local development, or in memory for tests.
import { SCHEMA } from "./schema.js";
import { HttpError } from "./http.js";

type Row = Record<string, any>;
interface Db { query<T = Row>(sql: string, params?: unknown[]): Promise<T[]> }

let db: Promise<Db> | null = null;

async function connect(): Promise<Db> {
  // Neon via the Vercel Marketplace sets DATABASE_URL (or <PREFIX>_DATABASE_URL / POSTGRES_URL with a custom prefix).
  const url = process.env.DATABASE_URL ?? process.env.POSTGRES_URL ??
    Object.entries(process.env).find(([k, v]) => /_(DATABASE_URL|POSTGRES_URL)$/.test(k) && v)?.[1];
  if (url) {
    const { neon } = await import("@neondatabase/serverless");
    const sql = neon(url);
    return { query: async (text, params = []) => (await sql.query(text, params)) as any[] };
  }
  if (process.env.VERCEL) {
    throw new HttpError(503, "The database isn't connected yet. Add Neon Postgres to this Vercel project (it sets DATABASE_URL).");
  }
  const { PGlite } = await import("@electric-sql/pglite");
  const dir = process.env.VERIFUR_DB_DIR ?? ".data/pglite";
  if (dir !== "memory") (await import("node:fs")).mkdirSync(dir, { recursive: true });
  const pg = dir === "memory" ? new PGlite() : new PGlite(dir);
  await pg.waitReady;
  return { query: async (text, params = []) => (await pg.query(text, params as any[])).rows as any[] };
}

export function getDb(): Promise<Db> {
  if (!db) db = connect().catch((e) => { db = null; throw e; });
  return db;
}

export async function q<T = Row>(sql: string, params: unknown[] = []): Promise<T[]> {
  return (await getDb()).query<T>(sql, params);
}

export async function one<T = Row>(sql: string, params: unknown[] = []): Promise<T | undefined> {
  return (await q<T>(sql, params))[0];
}

let migrated = false;
export async function migrate(force = false): Promise<void> {
  if (migrated && !force) return;
  const statements = SCHEMA
    .split(/;\s*\n/).map((s) => s.replace(/--.*$/gm, "").trim()).filter(Boolean);
  for (const s of statements) await q(s);
  migrated = true;
}

/** For tests: forget the connection so the next call opens a fresh database. */
export function resetDbForTests() { db = null; migrated = false; }

/** Multi-row insert in chunks (one round trip per chunk, important over Neon's HTTP driver). */
export async function batchInsert(table: string, cols: string[], rows: unknown[][], onConflict = "on conflict do nothing") {
  const per = Math.max(1, Math.floor(30000 / cols.length));
  for (let i = 0; i < rows.length; i += per) {
    const chunk = rows.slice(i, i + per);
    const params: unknown[] = [];
    const values = chunk.map((r) => `(${r.map((v) => { params.push(v); return `$${params.length}`; }).join(",")})`).join(",");
    await q(`insert into ${table} (${cols.join(",")}) values ${values} ${onConflict}`, params);
  }
}
