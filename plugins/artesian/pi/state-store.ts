// SPDX-License-Identifier: Apache-2.0
import fs from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";

const require = createRequire(import.meta.url);
const ISO_DREAM_DIR_RE = /^\d{4}-\d{2}-\d{2}T/;

export interface StoredAnchor {
  agentId: string;
  sessionId: string | null;
  currentTask: string;
  nextStep: string;
  updatedAt: string;
}

export interface StoredCompaction {
  id: number;
  agentId: string;
  sessionId: string;
  tokensBefore: number | null;
  summaryChars: number | null;
  goal: string;
  nextStep: string;
  createdAt: string;
  syncedAt: string | null;
}

export interface OutboxItem {
  id: number;
  kind: string;
  agentId: string;
  sessionId: string;
  payload: Record<string, unknown>;
  createdAt: string;
  attempts: number;
  lastError: string | null;
}

export interface StateStoreStats {
  anchor: StoredAnchor | null;
  compactionCount: number;
  pendingOutbox: number;
  lastCompaction: StoredCompaction | null;
  lastDreamAt: string | null;
}

export interface FlushResult {
  sent: number;
  failed: number;
  remaining: number;
}

interface SqliteStatement {
  run(...params: unknown[]): { changes?: number | bigint; lastInsertRowid?: number | bigint };
  get(...params: unknown[]): Record<string, unknown> | undefined;
  all(...params: unknown[]): Record<string, unknown>[];
}

interface SqliteDatabase {
  exec(sql: string): void;
  prepare(sql: string): SqliteStatement;
  close(): void;
}

function loadDatabaseSync(): (new (dbPath: string) => SqliteDatabase) | undefined {
  try {
    const mod = require("node:sqlite") as { DatabaseSync?: new (dbPath: string) => SqliteDatabase };
    return typeof mod?.DatabaseSync === "function" ? mod.DatabaseSync : undefined;
  } catch {
    return undefined;
  }
}

export class ArtesianPiStateStore {
  private readonly db: SqliteDatabase;
  private closed = false;

  constructor(db: SqliteDatabase) {
    this.db = db;
    this.initSchema();
  }

  private initSchema(): void {
    this.db.exec(`
      PRAGMA journal_mode = WAL;
      PRAGMA busy_timeout = 5000;
      PRAGMA synchronous = NORMAL;

      CREATE TABLE IF NOT EXISTS anchors (
        agent_id TEXT PRIMARY KEY,
        session_id TEXT,
        current_task TEXT NOT NULL,
        next_step TEXT NOT NULL,
        updated_at TEXT NOT NULL
      );

      CREATE TABLE IF NOT EXISTS compactions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        agent_id TEXT NOT NULL,
        session_id TEXT NOT NULL,
        tokens_before INTEGER,
        summary_chars INTEGER,
        goal TEXT NOT NULL,
        next_step TEXT NOT NULL,
        created_at TEXT NOT NULL,
        synced_at TEXT
      );
      CREATE INDEX IF NOT EXISTS idx_compactions_agent ON compactions (agent_id, id DESC);

      CREATE TABLE IF NOT EXISTS sync_outbox (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        kind TEXT NOT NULL,
        agent_id TEXT NOT NULL,
        session_id TEXT NOT NULL,
        payload_json TEXT NOT NULL,
        created_at TEXT NOT NULL,
        attempts INTEGER NOT NULL DEFAULT 0,
        last_error TEXT
      );
      CREATE INDEX IF NOT EXISTS idx_sync_outbox_pending ON sync_outbox (id ASC);

      CREATE TABLE IF NOT EXISTS dreams (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        agent_id TEXT NOT NULL,
        out_dir TEXT NOT NULL,
        created_at TEXT NOT NULL
      );
      CREATE INDEX IF NOT EXISTS idx_dreams_agent ON dreams (agent_id, id DESC);
    `);
  }

  upsertAnchor(params: {
    agentId: string;
    sessionId?: string | null;
    currentTask: string;
    nextStep: string;
  }): void {
    if (this.closed) return;
    const now = new Date().toISOString();
    this.db
      .prepare(
        `INSERT INTO anchors (agent_id, session_id, current_task, next_step, updated_at)
         VALUES (?, ?, ?, ?, ?)
         ON CONFLICT(agent_id) DO UPDATE SET
           session_id = excluded.session_id,
           current_task = excluded.current_task,
           next_step = excluded.next_step,
           updated_at = excluded.updated_at`,
      )
      .run(params.agentId, params.sessionId ?? null, params.currentTask, params.nextStep, now);
  }

  getAnchor(agentId: string): StoredAnchor | null {
    if (this.closed) return null;
    const row = this.db
      .prepare(
        `SELECT agent_id, session_id, current_task, next_step, updated_at
         FROM anchors WHERE agent_id = ?`,
      )
      .get(agentId);
    if (!row) return null;
    return {
      agentId: String(row.agent_id),
      sessionId: row.session_id === null || row.session_id === undefined ? null : String(row.session_id),
      currentTask: String(row.current_task),
      nextStep: String(row.next_step),
      updatedAt: String(row.updated_at),
    };
  }

  recordCompaction(params: {
    agentId: string;
    sessionId: string;
    tokensBefore?: number | null;
    summaryChars?: number | null;
    goal: string;
    nextStep: string;
    maxKeep?: number;
  }): number | null {
    if (this.closed) return null;
    const now = new Date().toISOString();
    const res = this.db
      .prepare(
        `INSERT INTO compactions (agent_id, session_id, tokens_before, summary_chars, goal, next_step, created_at)
         VALUES (?, ?, ?, ?, ?, ?, ?)`,
      )
      .run(
        params.agentId,
        params.sessionId,
        params.tokensBefore ?? null,
        params.summaryChars ?? null,
        params.goal,
        params.nextStep,
        now,
      );
    const keep = params.maxKeep ?? 50;
    this.db
      .prepare(
        `DELETE FROM compactions
         WHERE agent_id = ? AND id NOT IN (
           SELECT id FROM compactions WHERE agent_id = ? ORDER BY id DESC LIMIT ?
         )`,
      )
      .run(params.agentId, params.agentId, keep);
    return res?.lastInsertRowid !== undefined ? Number(res.lastInsertRowid) : null;
  }

  markCompactionSynced(id: number): void {
    if (this.closed) return;
    this.db
      .prepare(`UPDATE compactions SET synced_at = ? WHERE id = ?`)
      .run(new Date().toISOString(), id);
  }

  enqueueSync(params: {
    kind: string;
    agentId: string;
    sessionId: string;
    payload: Record<string, unknown>;
  }): void {
    if (this.closed) return;
    const now = new Date().toISOString();
    if (params.kind === "session_checkpoint") {
      this.db
        .prepare(`DELETE FROM sync_outbox WHERE kind = ? AND agent_id = ? AND session_id = ?`)
        .run(params.kind, params.agentId, params.sessionId);
    }
    this.db
      .prepare(
        `INSERT INTO sync_outbox (kind, agent_id, session_id, payload_json, created_at, attempts)
         VALUES (?, ?, ?, ?, ?, 0)`,
      )
      .run(params.kind, params.agentId, params.sessionId, JSON.stringify(params.payload), now);
  }

  pendingOutboxCount(): number {
    if (this.closed) return 0;
    const row = this.db.prepare(`SELECT COUNT(*) AS cnt FROM sync_outbox`).get();
    return Number(row?.cnt ?? 0);
  }

  async flushSync(
    runner: (item: OutboxItem) => Promise<{ ok: boolean; error?: string }>,
    opts: { maxBatch?: number; maxAttempts?: number } = {},
  ): Promise<FlushResult> {
    if (this.closed) return { sent: 0, failed: 0, remaining: 0 };
    const maxBatch = opts.maxBatch ?? 5;
    const maxAttempts = opts.maxAttempts ?? 8;
    const rows = this.db
      .prepare(
        `SELECT id, kind, agent_id, session_id, payload_json, created_at, attempts, last_error
         FROM sync_outbox ORDER BY id ASC LIMIT ?`,
      )
      .all(maxBatch);

    let sent = 0;
    let failed = 0;
    for (const row of rows) {
      if (this.closed) break;
      const id = Number(row.id);
      const attempts = Number(row.attempts ?? 0);
      let payload: Record<string, unknown> = {};
      try {
        const parsed: unknown = JSON.parse(String(row.payload_json));
        if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
          payload = parsed as Record<string, unknown>;
        }
      } catch {
        this.db.prepare(`DELETE FROM sync_outbox WHERE id = ?`).run(id);
        failed += 1;
        continue;
      }

      const item: OutboxItem = {
        id,
        kind: String(row.kind),
        agentId: String(row.agent_id),
        sessionId: String(row.session_id),
        payload,
        createdAt: String(row.created_at),
        attempts,
        lastError: row.last_error === null || row.last_error === undefined ? null : String(row.last_error),
      };

      const res = await runner(item);
      if (this.closed) break;
      if (res.ok) {
        this.db.prepare(`DELETE FROM sync_outbox WHERE id = ?`).run(id);
        if (typeof payload.compactionId === "number") {
          this.markCompactionSynced(payload.compactionId);
        }
        sent += 1;
      } else {
        const nextAttempts = attempts + 1;
        if (nextAttempts >= maxAttempts) {
          this.db.prepare(`DELETE FROM sync_outbox WHERE id = ?`).run(id);
        } else {
          this.db
            .prepare(`UPDATE sync_outbox SET attempts = ?, last_error = ? WHERE id = ?`)
            .run(nextAttempts, (res.error ?? "sync failed").slice(0, 400), id);
        }
        failed += 1;
      }
    }

    return { sent, failed, remaining: this.pendingOutboxCount() };
  }

  shouldRunDream(agentId: string, cooldownSec: number): boolean {
    if (this.closed || cooldownSec <= 0) return true;
    const row = this.db
      .prepare(`SELECT created_at FROM dreams WHERE agent_id = ? ORDER BY id DESC LIMIT 1`)
      .get(agentId);
    if (!row?.created_at) return true;
    const lastMs = Date.parse(String(row.created_at));
    if (!Number.isFinite(lastMs)) return true;
    return Date.now() - lastMs >= cooldownSec * 1000;
  }

  recordDream(params: { agentId: string; outDir: string; maxKeep?: number }): void {
    if (this.closed) return;
    this.db
      .prepare(`INSERT INTO dreams (agent_id, out_dir, created_at) VALUES (?, ?, ?)`)
      .run(params.agentId, params.outDir, new Date().toISOString());
    const keep = params.maxKeep ?? 50;
    this.db
      .prepare(
        `DELETE FROM dreams
         WHERE agent_id = ? AND id NOT IN (
           SELECT id FROM dreams WHERE agent_id = ? ORDER BY id DESC LIMIT ?
         )`,
      )
      .run(params.agentId, params.agentId, keep);
  }

  getStats(agentId: string): StateStoreStats {
    if (this.closed) {
      return {
        anchor: null,
        compactionCount: 0,
        pendingOutbox: 0,
        lastCompaction: null,
        lastDreamAt: null,
      };
    }
    const anchor = this.getAnchor(agentId);
    const countRow = this.db
      .prepare(`SELECT COUNT(*) AS cnt FROM compactions WHERE agent_id = ?`)
      .get(agentId);
    const lastCmp = this.db
      .prepare(
        `SELECT id, agent_id, session_id, tokens_before, summary_chars, goal, next_step, created_at, synced_at
         FROM compactions WHERE agent_id = ? ORDER BY id DESC LIMIT 1`,
      )
      .get(agentId);
    const lastDream = this.db
      .prepare(`SELECT created_at FROM dreams WHERE agent_id = ? ORDER BY id DESC LIMIT 1`)
      .get(agentId);
    return {
      anchor,
      compactionCount: Number(countRow?.cnt ?? 0),
      pendingOutbox: this.pendingOutboxCount(),
      lastCompaction: lastCmp
        ? {
            id: Number(lastCmp.id),
            agentId: String(lastCmp.agent_id),
            sessionId: String(lastCmp.session_id),
            tokensBefore:
              lastCmp.tokens_before === null || lastCmp.tokens_before === undefined
                ? null
                : Number(lastCmp.tokens_before),
            summaryChars:
              lastCmp.summary_chars === null || lastCmp.summary_chars === undefined
                ? null
                : Number(lastCmp.summary_chars),
            goal: String(lastCmp.goal),
            nextStep: String(lastCmp.next_step),
            createdAt: String(lastCmp.created_at),
            syncedAt:
              lastCmp.synced_at === null || lastCmp.synced_at === undefined
                ? null
                : String(lastCmp.synced_at),
          }
        : null,
      lastDreamAt:
        lastDream?.created_at === null || lastDream?.created_at === undefined
          ? null
          : String(lastDream.created_at),
    };
  }

  close(): void {
    if (this.closed) return;
    this.closed = true;
    try {
      this.db.close();
    } catch {
      // Fail-open during shutdown.
    }
  }
}

/** Open the multi-process-safe SQLite WAL state store, or return undefined if unavailable. */
export function openPiStateStore(dbPath: string | undefined): ArtesianPiStateStore | undefined {
  const clean = (dbPath ?? "").trim();
  if (!clean) return undefined;
  const DatabaseSync = loadDatabaseSync();
  if (!DatabaseSync) return undefined;
  try {
    const parent = path.dirname(clean);
    fs.mkdirSync(parent, { recursive: true, mode: 0o700 });
    const db = new DatabaseSync(clean);
    try {
      fs.chmodSync(clean, 0o600);
    } catch {
      // Best-effort permissions tightening.
    }
    return new ArtesianPiStateStore(db);
  } catch {
    return undefined;
  }
}

/** Prune older ISO-timestamped dream bundle directories while keeping non-ISO dirs untouched. */
export function pruneDreamDirectories(baseDir: string, keep: number = 5): string[] {
  const maxKeep = Math.max(0, Math.floor(keep));
  let entries: fs.Dirent[];
  try {
    entries = fs.readdirSync(baseDir, { withFileTypes: true });
  } catch {
    return [];
  }
  const isoDirs = entries
    .filter((entry) => entry.isDirectory() && ISO_DREAM_DIR_RE.test(entry.name))
    .map((entry) => entry.name)
    .sort((a, b) => (a < b ? 1 : a > b ? -1 : 0));

  const toRemove = isoDirs.slice(maxKeep);
  const removed: string[] = [];
  for (const name of toRemove) {
    try {
      fs.rmSync(path.join(baseDir, name), { recursive: true, force: true });
      removed.push(name);
    } catch {
      // Ignore concurrent cleanup races across processes.
    }
  }
  return removed;
}
