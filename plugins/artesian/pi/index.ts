// SPDX-License-Identifier: Apache-2.0
import { execFile, spawn } from "node:child_process";
import { createHash } from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import type { ExtensionAPI, SessionEntry } from "@earendil-works/pi-coding-agent";

import {
  MAX_STAGNANT_COMPACTIONS,
  openPiStateStore,
  pruneDreamDirectories,
  type AnchorKey,
  type CompactionProgress,
  type ArtesianPiStateStore,
  type OutboxItem,
} from "./state-store.ts";

type SessionContext = {
  sessionManager?: {
    getSessionId?: () => string;
    getSessionFile?: () => string | undefined;
  };
  model?: { contextWindow?: number };
  hasUI?: boolean;
  ui?: { notify?: (message: string, level: "error") => void };
};

function compactionFits(
  event: {
    preparation?: {
      firstKeptEntryId?: string;
      settings?: { reserveTokens?: number };
      requiredWorkingSetTokens?: number;
      availableTokens?: number;
    };
    branchEntries?: SessionEntry[];
  },
  ctx: SessionContext,
): boolean {
  const prep = event.preparation;
  if (prep?.requiredWorkingSetTokens !== undefined && prep.availableTokens !== undefined) {
    return prep.requiredWorkingSetTokens <= prep.availableTokens;
  }
  const contextWindow = ctx?.model?.contextWindow;
  const kept = event.branchEntries?.findIndex((entry) => entry.id === prep?.firstKeptEntryId) ?? -1;
  if (contextWindow === undefined || kept < 0) return true;
  const retained = event.branchEntries?.slice(kept) ?? [];
  const tokens = retained.reduce((sum, entry) =>
    sum + (entry.type === "message" ? Math.ceil(extractContentText(entry.message.content).length / 4) : 0), 0);
  return tokens <= contextWindow - (prep?.settings?.reserveTokens ?? 0);
}

function compactionFailure(
  pi: ExtensionAPI,
  ctx: SessionContext,
  progress: CompactionProgress,
  code: "compaction_livelock" | "working_set_infeasible",
) {
  const failure = { event: "session_compact_failed", code, retryable: false, ...progress };
  pi.events?.emit("session_compact_failed", failure);
  if (ctx?.hasUI !== false) ctx?.ui?.notify?.(code, "error");
  return { cancel: true as const };
}

const DEFAULT_MAX_BUFFER = 1024 * 1024;
const DEFAULT_BOUND_CHARS = 1600;
const COMPACTION_BOUND_CHARS = 2400;
const DEFAULT_MAX_COMPACTION_FILES = 30;
const DEFAULT_MAX_PREV_SUMMARY_CHARS = 6000;
const DEFAULT_DREAM_KEEP = 5;
const DEFAULT_DREAM_COOLDOWN_SEC = 1800;
const DEFAULT_PROMPT_RECALL_MAX_TOKENS = 350;
const DEFAULT_PROMPT_RECALL_TIMEOUT_MS = 2500;
const CANDIDATE_QUEUE_MAX_ENTRIES = 200;
const CANDIDATE_QUEUE_MAX_BYTES = 512 * 1024;
const CANDIDATE_QUEUE_TTL_MS = 14 * 86_400 * 1000;
const CANDIDATE_MAX_CHARS = 1500;

export interface CandidateQueueScope {
  collection: string;
  project: string;
  boundaryId: string;
}

export interface CandidateEntry {
  seq: number;
  id: string;
  scope_hash: string;
  content_hash: string;
  collection: string;
  project: string;
  boundary_id: string;
  harness: string;
  event: string;
  kind: string;
  content: string;
  session_id?: string;
  created_at: string;
}

export function computeCandidateScopeHash(scope: CandidateQueueScope): string {
  return createHash("sha256")
    .update(`${scope.collection}\0${scope.project}\0${scope.boundaryId}`)
    .digest("hex")
    .slice(0, 16);
}

function stripTomlComment(line: string): string {
  let quote: "'" | '"' | null = null;
  let escaped = false;
  for (let i = 0; i < line.length; i += 1) {
    const ch = line[i];
    if (quote === '"') {
      if (escaped) {
        escaped = false;
      } else if (ch === "\\") {
        escaped = true;
      } else if (ch === '"') {
        quote = null;
      }
      continue;
    }
    if (quote === "'") {
      if (ch === "'") quote = null;
      continue;
    }
    if (ch === '"' || ch === "'") {
      quote = ch;
    } else if (ch === "#") {
      return line.slice(0, i);
    }
  }
  return line;
}

function parseTomlStringValue(raw: string): string | undefined {
  const trimmed = raw.trim();
  if (trimmed.length < 2) return undefined;
  if (trimmed.startsWith('"') && trimmed.endsWith('"')) {
    try {
      const parsed = JSON.parse(trimmed);
      return typeof parsed === "string" && parsed.trim() ? parsed.trim() : undefined;
    } catch {
      return undefined;
    }
  }
  if (trimmed.startsWith("'") && trimmed.endsWith("'")) {
    const inner = trimmed.slice(1, -1).trim();
    return inner || undefined;
  }
  return undefined;
}

export function parseArtesianConfigScope(tomlText: string): {
  collection?: string;
  project?: string;
  boundaryId?: string;
} {
  let section = "";
  const out: { collection?: string; project?: string; boundaryId?: string } = {};
  for (const rawLine of (tomlText ?? "").split(/\r?\n/)) {
    const line = stripTomlComment(rawLine).trim();
    if (!line) continue;
    const secMatch = line.match(/^\[([^\]]+)\]$/);
    if (secMatch) {
      section = secMatch[1].trim();
      continue;
    }
    if (section !== "memory") continue;
    const eq = line.indexOf("=");
    if (eq <= 0) continue;
    const key = line.slice(0, eq).trim();
    const val = parseTomlStringValue(line.slice(eq + 1));
    if (!val) continue;
    if (key === "collection") out.collection = val;
    else if (key === "project") out.project = val;
    else if (key === "boundary_id") out.boundaryId = val;
  }
  return out;
}

export function resolveActiveConfigPath(
  env: Record<string, string | undefined> = process.env,
  cwd: string = process.cwd(),
): string | undefined {
  const explicit = env.ARTESIAN_CONFIG?.trim();
  if (explicit) return explicit;
  let dir = path.resolve(cwd);
  while (true) {
    const candidate = path.join(dir, "artesian.toml");
    if (fs.existsSync(candidate)) return candidate;
    const parent = path.dirname(dir);
    if (parent === dir) break;
    dir = parent;
  }
  const xdg = env.XDG_CONFIG_HOME?.trim();
  if (xdg) {
    const xdgCfg = path.join(xdg, "artesian", "artesian.toml");
    if (fs.existsSync(xdgCfg)) return xdgCfg;
  }
  const home = env.HOME?.trim() || os.homedir();
  const homeCfg = path.join(home, ".config", "artesian", "artesian.toml");
  if (fs.existsSync(homeCfg)) return homeCfg;
  return undefined;
}

function deriveNamespaceBoundary(project: string | undefined): string | undefined {
  if (!project || !project.includes("/")) return undefined;
  const parts = project.split("/");
  if (parts[1] && parts[2] === "work" && parts[3]) return `${parts[1]}:work:${parts[3]}`;
  if (parts[1] && (!parts[2] || parts[2] === "general" || parts[2] === "personal")) {
    return `${parts[1]}:personal`;
  }
  return undefined;
}

/**
 * Resolve the effective candidate queue scope from env overrides and active `artesian.toml`.
 * Returns `undefined` when scope is unresolved so distinct unconfigured projects never collapse
 * into a shared `default/shared/legacy` queue.
 */
export function resolveCandidateQueueScope(opts: {
  env?: Record<string, string | undefined>;
  cwd?: string;
} = {}): CandidateQueueScope | undefined {
  const env = opts.env ?? process.env;
  const cwd = opts.cwd ?? process.cwd();
  const activeConfig = resolveActiveConfigPath(env, cwd);
  let cfgScope: { collection?: string; project?: string; boundaryId?: string } = {};
  let configDigest = "";
  if (activeConfig) {
    try {
      const buf = fs.readFileSync(activeConfig);
      configDigest = createHash("sha256").update(buf).digest("hex");
      cfgScope = parseArtesianConfigScope(buf.toString("utf8"));
    } catch {
      // Missing or unreadable config leaves file-derived scope unresolved.
    }
  }
  const collection = env.ARTESIAN_COLLECTION?.trim() || cfgScope.collection;
  const project = env.ARTESIAN_PROJECT?.trim() || cfgScope.project;
  if (!collection || !project) return undefined;
  const boundaryId =
    env.ARTESIAN_BOUNDARY_ID?.trim()
    || deriveNamespaceBoundary(project)
    || cfgScope.boundaryId
    || (activeConfig && configDigest ? JSON.stringify([activeConfig, configDigest, project]) : undefined);
  if (!boundaryId || boundaryId === "legacy") return undefined;
  return { collection, project, boundaryId };
}

export function resolveCandidateQueuePath(
  scope: CandidateQueueScope,
  env: Record<string, string | undefined> = process.env,
): string {
  const statsDir = env.ARTESIAN_STATS_DIR?.trim();
  const xdgState = env.XDG_STATE_HOME?.trim();
  const base = statsDir
    ? statsDir
    : xdgState
      ? path.join(xdgState, "artesian")
      : path.join(os.homedir(), ".artesian");
  return path.join(base, "candidates", `${computeCandidateScopeHash(scope)}.jsonl`);
}

const KNOWN_SECRET_PREFIX_RE =
  /^(?:sk-|sk-ant-|sk-proj-|ghp_|gho_|ghu_|ghs_|ghr_|github_pat_|AKIA|ASIA|xox[baprs]-|AIza|glpat-|npm_|pypi-|hf_).{8,}$/;

/** Fail-closed secret detector matching crates/artesian-cli/src/candidate_queue.rs. */
export function isSecretOrUncertain(text: string): boolean {
  const lower = (text ?? "").toLowerCase();
  if (lower.includes("-----begin ") && lower.includes("private key-----")) return true;
  if (lower.includes("bearer ") || lower.includes("authorization: basic ")) return true;
  if (/[a-z][a-z0-9+.-]*:\/\/[^/\s?#"']+@/i.test(text ?? "")) return true;
  for (const line of (text ?? "").split(/\r?\n/)) {
    const ll = line.toLowerCase();
    const hasKey = /(?:password|passwd|api_key|apikey|api key|client_secret|access_key|secret_key|private_key|auth_token|access_token|refresh_token|x-api-key|secret|credential|token)/.test(ll);
    if (hasKey && (ll.includes("=") || ll.includes(":"))) {
      const idx = ll.indexOf("=") >= 0 ? ll.indexOf("=") : ll.indexOf(":");
      const val = line.slice(idx + 1).trim().toLowerCase();
      if (val && val !== "none" && val !== "null" && val !== "redacted" && val !== "[redacted]") {
        return true;
      }
    }
  }
  for (const rawTok of (text ?? "").split(/[\s"',;()[\]{}]+/)) {
    const tok = rawTok.replace(/^[.`<>]+|[.`<>]+$/g, "");
    if (!tok) continue;
    if (KNOWN_SECRET_PREFIX_RE.test(tok)) return true;
    if (tok.startsWith("eyJ") && tok.length >= 32 && tok.split(".").length === 3) return true;
    if (
      tok.length >= 32 &&
      !tok.startsWith("http://") &&
      !tok.startsWith("https://") &&
      !(tok.includes("/") && !tok.includes("+") && !tok.includes("=")) &&
      /^[A-Za-z0-9_+\-/=]+$/.test(tok)
    ) {
      const mixed = /[A-Z]/.test(tok) && /[a-z]/.test(tok) && /[0-9]/.test(tok);
      const longHex = tok.length >= 40 && /^[0-9a-fA-F]+$/.test(tok);
      const distinct = new Set(tok).size;
      if ((mixed || longHex) && distinct >= 14) return true;
    }
  }
  return false;
}

export function detectCandidateSalience(raw: string): string | undefined {
  if (!raw || isNonAnchorPrompt(raw)) return undefined;
  const cleaned = stripHostPromptWrappers(raw).trim();
  if (cleaned.length < 24 || isTrivialAck(cleaned)) return undefined;
  if (!cleaned.includes("\n") && cleaned.endsWith("?") && !cleaned.includes(".")) return undefined;
  const lower = cleaned.toLowerCase();
  const rules: Array<[string, readonly string[]]> = [
    ["invariant", ["invariant", "must never", "always use", "never use", "never dump", "fail closed", "fail-closed", "hard rule", "инвариант", "никогда не", "всегда используй"]],
    ["decision", ["decided to", "decision:", "we chose", "agreed to", "standardize on", "canonical format", "решили ", "решение:", "выбрали "]],
    ["fix", ["root cause", "fixed by", "fix was", "resolved by", "regression test", "verified fix", "причина:", "исправили через", "корневая причина"]],
    ["rejected", ["rejected ", "ruled out", "won't work", "did not work", "avoid using", "deprecated ", "отклонили", "не подходит"]],
    ["gotcha", ["gotcha", "workaround", "caveat", "watch out", "silently fails", "pitfall", "подводный камень", "обходной путь"]],
    ["config", ["timeout =", "timeout=", "default_port", "port =", "port=", "threshold", "cap =", "max_entries", "ttl =", "0600", "0700"]],
  ];
  for (const [kind, needles] of rules) {
    if (needles.some((n) => lower.includes(n))) return kind;
  }
  return undefined;
}

/** Append a candidate entry to the scope-bound 0600 JSONL queue (fail-closed on secrets). */
export function appendScopedCandidate(opts: {
  scope: CandidateQueueScope;
  event: string;
  content: string;
  harness?: string;
  sessionId?: string;
  env?: Record<string, string | undefined>;
  now?: Date;
  forceKind?: string;
}): { status: "enqueued" | "duplicate" | "dropped_secret" | "dropped_not_salient"; path: string; entry?: CandidateEntry } {
  const queuePath = resolveCandidateQueuePath(opts.scope, opts.env ?? process.env);
  const fullCleaned = stripHostPromptWrappers(opts.content).trim();
  if (!fullCleaned) return { status: "dropped_not_salient", path: queuePath };
  // Fail-closed secret check must inspect the full untruncated input before slicing.
  if (isSecretOrUncertain(fullCleaned)) return { status: "dropped_secret", path: queuePath };
  const cleaned = fullCleaned.slice(0, CANDIDATE_MAX_CHARS);
  const kind = opts.forceKind ?? detectCandidateSalience(cleaned);
  if (!kind) return { status: "dropped_not_salient", path: queuePath };

  const dir = path.dirname(queuePath);
  fs.mkdirSync(dir, { recursive: true, mode: 0o700 });
  try {
    fs.chmodSync(dir, 0o700);
  } catch {
    // Ignore on non-POSIX filesystems.
  }

  const now = opts.now ?? new Date();
  const cutoffMs = now.getTime() - CANDIDATE_QUEUE_TTL_MS;
  const scopeHash = computeCandidateScopeHash(opts.scope);
  const normalized = cleaned.replace(/\s+/g, " ").toLowerCase();
  const contentHash = createHash("sha256").update(normalized).digest("hex").slice(0, 32);

  let entries: CandidateEntry[] = [];
  if (fs.existsSync(queuePath)) {
    const raw = fs.readFileSync(queuePath, "utf8");
    for (const line of raw.split(/\r?\n/)) {
      const t = line.trim();
      if (!t) continue;
      try {
        const parsed = JSON.parse(t) as CandidateEntry;
        const ts = Date.parse(parsed.created_at);
        if (Number.isFinite(ts) && ts >= cutoffMs) entries.push(parsed);
      } catch {
        // Ignore corrupt trailing line.
      }
    }
  }

  if (entries.some((e) => e.scope_hash === scopeHash && e.content_hash === contentHash)) {
    return { status: "duplicate", path: queuePath };
  }

  const maxSeq = entries.reduce((m, e) => (e.seq > m ? e.seq : m), 0);
  const entry: CandidateEntry = {
    seq: maxSeq + 1,
    id: `cand-${scopeHash}-${maxSeq + 1}`,
    scope_hash: scopeHash,
    content_hash: contentHash,
    collection: opts.scope.collection,
    project: opts.scope.project,
    boundary_id: opts.scope.boundaryId,
    harness: opts.harness ?? "pi",
    event: opts.event,
    kind,
    content: cleaned,
    ...(opts.sessionId ? { session_id: opts.sessionId } : {}),
    created_at: now.toISOString(),
  };
  entries.push(entry);
  if (entries.length > CANDIDATE_QUEUE_MAX_ENTRIES) {
    entries = entries.slice(entries.length - CANDIDATE_QUEUE_MAX_ENTRIES);
  }
  let serialized = "";
  while (entries.length > 0) {
    serialized = entries.map((e) => JSON.stringify(e)).join("\n") + "\n";
    if (Buffer.byteLength(serialized, "utf8") <= CANDIDATE_QUEUE_MAX_BYTES) break;
    entries.shift();
  }

  const tmpPath = path.join(dir, `.${path.basename(queuePath)}.${process.pid}.${Date.now()}.tmp`);
  fs.writeFileSync(tmpPath, serialized, { mode: 0o600 });
  try {
    fs.chmodSync(tmpPath, 0o600);
  } catch {
    // Ignore on non-POSIX filesystems.
  }
  fs.renameSync(tmpPath, queuePath);
  try {
    fs.chmodSync(queuePath, 0o600);
  } catch {
    // Ignore on non-POSIX filesystems.
  }
  return { status: "enqueued", path: queuePath, entry };
}

export function buildPromptRecallArgs(query: string, configPath?: string, project?: string): string[] {
  return [
    "memory",
    "context",
    "--limit",
    "4",
    "--index-chars",
    String(DEFAULT_PROMPT_RECALL_MAX_TOKENS * 4),
    ...(project ? ["--project", project] : []),
    ...(configPath ? ["--config", configPath] : []),
    boundText(query, 240),
  ];
}

/** Empty-suppressed, token-bounded formatter for before_agent_start recall (<=350 tokens). */
export function formatBoundedRecall(
  rawStdout: string,
  maxTokens: number = DEFAULT_PROMPT_RECALL_MAX_TOKENS,
): string | undefined {
  if (!rawStdout || !hasMeaningfulOutput(rawStdout)) return undefined;
  const cleaned = filterSessionSnapshotsFromText(rawStdout);
  if (!cleaned || !hasMeaningfulOutput(cleaned)) return undefined;
  const maxChars = Math.max(0, maxTokens * 4);
  if (maxChars === 0) return undefined;
  return boundText(cleaned, maxChars);
}

export interface ArtesianCliResult {
  ok: boolean;
  stdout: string;
  error?: string;
}

export interface AnchorSetParams {
  currentTask: string;
  nextStep: string;
  configPath?: string;
  anchorRoot?: string;
}

export interface SessionCheckpointParams {
  sessionId: string;
  currentTask: string;
  nextStep: string;
  configPath?: string;
  project?: string;
  agentId?: string;
}

export interface DreamParams {
  outDir: string;
  configPath?: string;
  diary?: boolean;
}

/** Derive a stable agent id for Artesian checkpoints and scoped local anchors. */
export function resolveAgentId(
  env: Record<string, string | undefined> = process.env,
  cwd: string = process.cwd(),
): string {
  const explicit = env.ARTESIAN_AGENT_ID?.trim();
  if (explicit) return explicit;
  const base = path.basename(cwd || "").trim();
  if (base && base !== "/" && base !== ".") {
    const clean = base.replace(/[^a-zA-Z0-9._-]/g, "-").slice(0, 48);
    if (clean) return `pi:${clean}`;
  }
  return "pi";
}

/** Resolve an isolated per-agent local root directory for fast anchor reads/writes. */
export function resolveScopedAnchorRoot(
  env: Record<string, string | undefined> = process.env,
  agentId: string = "pi",
): string | undefined {
  const base = env.ARTESIAN_ANCHOR_ROOT?.trim();
  if (!base) return undefined;
  const cleanId = (agentId || "pi").replace(/[^a-zA-Z0-9._-]/g, "-").slice(0, 64) || "pi";
  return path.join(base, cleanId);
}

export interface HostMcpToolInfo {
  toolName: string;
  capability: string;
  exposure?: string;
}

export interface HostMcpDiscoveryResult {
  providerName: string;
  available: boolean;
  registeredInHost: boolean;
  discoveredServers: string[];
  tools: HostMcpToolInfo[];
  capabilities: string[];
}

export function resolveHostMcpProvider(
  env: Record<string, string | undefined> = process.env,
): string | undefined {
  const value = env.ARTESIAN_PI_MCP_PROVIDER?.trim();
  return value || undefined;
}

export function resolvePluginMcpCommand(
  platform: NodeJS.Platform = process.platform,
  launcherPath: string = fileURLToPath(new URL("../bin/artesian-mcp", import.meta.url)),
  _env: Record<string, string | undefined> = process.env,
): { command: string; args?: string[] } {
  if (platform === "win32") {
    return { command: "python", args: [launcherPath] };
  }
  return { command: launcherPath };
}

export function shouldRegisterMcp(
  env: Record<string, string | undefined> = process.env,
  argv: readonly string[] = process.argv,
): boolean {
  if (env.PIADUCT_SUBAGENT === "1") return false;
  if (env.ARTESIAN_PI_NO_MCP === "1") return false;
  if (resolveHostMcpProvider(env)) return false;
  if (argv.includes("--no-mcp")) return false;
  return true;
}

function normalizeServerName(name: string): string {
  return name.trim().toLowerCase().replace(/-/g, "_");
}

function stripToolServerPrefix(toolName: string): { server?: string; tool: string } {
  const trimmed = toolName.trim();
  const mcpMatch = /^mcp__([a-zA-Z0-9._-]+)__(.+)$/.exec(trimmed);
  if (mcpMatch) return { server: mcpMatch[1], tool: mcpMatch[2] };
  const slashIdx = trimmed.indexOf("/");
  if (slashIdx > 0 && slashIdx < trimmed.length - 1) {
    return { server: trimmed.slice(0, slashIdx), tool: trimmed.slice(slashIdx + 1) };
  }
  return { tool: trimmed };
}

/** Normalize host MCP tool names (e.g. `mcp__corp_artesian__memory_find`) to dotted Artesian capabilities. */
export function canonicalizeArtesianCapability(rawTool: string): string {
  const { tool } = stripToolServerPrefix(rawTool);
  if (tool.includes(".")) return tool;
  if (/^memory_anchor_/.test(tool)) {
    return `memory.anchor.${tool.slice("memory_anchor_".length)}`;
  }
  if (/^(?:memory|session|tools)_/.test(tool)) {
    const idx = tool.indexOf("_");
    return `${tool.slice(0, idx)}.${tool.slice(idx + 1)}`;
  }
  return tool;
}

/** Pure filesystem lookup for the local `artesian` executable (works on Windows/macOS/Linux without spawning). */
export function isArtesianCliAvailable(
  binary: string,
  env: Record<string, string | undefined> = process.env,
  platform: NodeJS.Platform = process.platform,
): boolean {
  const bin = binary.trim();
  if (!bin) return false;
  const isWin = platform === "win32";
  const pathExtRaw = isWin ? (env.PATHEXT ?? ".EXE;.CMD;.BAT;.COM") : "";
  const exts = isWin
    ? pathExtRaw
        .split(";")
        .map((e) => e.trim())
        .filter(Boolean)
    : [];
  const hasExt = isWin && exts.some((ext) => bin.toLowerCase().endsWith(ext.toLowerCase()));
  const checkCandidate = (candidate: string): boolean => {
    try {
      return fs.existsSync(candidate) && fs.statSync(candidate).isFile();
    } catch {
      return false;
    }
  };
  const checkWithExts = (base: string): boolean => {
    if (checkCandidate(base)) return true;
    if (isWin && !hasExt) {
      for (const ext of exts) {
        if (checkCandidate(`${base}${ext}`) || checkCandidate(`${base}${ext.toLowerCase()}`)) {
          return true;
        }
      }
    }
    return false;
  };
  if (bin.includes("/") || bin.includes("\\")) {
    return checkWithExts(bin);
  }
  const pathSep = isWin ? ";" : ":";
  const pathEnv = env.PATH ?? env.Path ?? "";
  for (const dir of pathEnv.split(pathSep)) {
    const cleanDir = dir.trim();
    if (!cleanDir) continue;
    const sep = isWin && cleanDir.includes("\\") && !cleanDir.includes("/") ? "\\" : "/";
    const candidate = `${cleanDir.replace(/[\\/]+$/, "")}${sep}${bin}`;
    if (checkWithExts(candidate)) return true;
  }
  return false;
}

function inspectHostMcpServers(
  pi: Partial<ExtensionAPI>,
  targetNorm: string,
): { registeredInHost: boolean; discoveredServers: string[]; explicitlyUnavailable: boolean } {
  const raw = (pi as { getMcpServers?: () => unknown }).getMcpServers?.();
  const discovered = new Set<string>();
  let registeredInHost = false;
  let explicitlyUnavailable = false;

  const inspectEntry = (name: string, meta: unknown): void => {
    const cleanName = name.trim();
    if (!cleanName) return;
    discovered.add(cleanName);
    if (normalizeServerName(cleanName) !== targetNorm) return;
    if (meta && typeof meta === "object") {
      const m = meta as { enabled?: unknown; connected?: unknown; status?: unknown; state?: unknown };
      const status = typeof m.status === "string" ? m.status.toLowerCase() : typeof m.state === "string" ? m.state.toLowerCase() : "";
      if (
        m.enabled === false ||
        m.connected === false ||
        status === "error" ||
        status === "failed" ||
        status === "disconnected"
      ) {
        explicitlyUnavailable = true;
        return;
      }
    }
    registeredInHost = true;
  };

  if (Array.isArray(raw)) {
    for (const item of raw) {
      if (typeof item === "string") inspectEntry(item, undefined);
      else if (item && typeof item === "object") {
        const entry = item as { name?: unknown; id?: unknown };
        const name = typeof entry.name === "string" ? entry.name : typeof entry.id === "string" ? entry.id : "";
        inspectEntry(name, item);
      }
    }
  } else if (raw instanceof Map) {
    for (const [k, v] of raw.entries()) inspectEntry(String(k), v);
  } else if (raw && typeof raw === "object") {
    for (const [k, v] of Object.entries(raw as Record<string, unknown>)) inspectEntry(k, v);
  }

  return {
    registeredInHost,
    discoveredServers: [...discovered].sort(),
    explicitlyUnavailable,
  };
}

/** Discover a host-managed Artesian MCP provider and its non-hidden capabilities without registering anything. */
export function discoverHostMcpProvider(
  pi: Partial<ExtensionAPI>,
  providerName: string,
): HostMcpDiscoveryResult {
  const cleanProvider = providerName.trim();
  const targetNorm = normalizeServerName(cleanProvider);
  const { registeredInHost, discoveredServers, explicitlyUnavailable } = inspectHostMcpServers(pi, targetNorm);

  const host = pi as {
    getAllTools?: () => unknown;
    getActiveTools?: () => unknown;
  };
  const hasToolInspector =
    typeof host.getAllTools === "function" || typeof host.getActiveTools === "function";
  const rawTools =
    typeof host.getAllTools === "function"
      ? host.getAllTools()
      : typeof host.getActiveTools === "function"
        ? host.getActiveTools()
        : [];

  const toolsByName = new Map<string, HostMcpToolInfo>();
  if (Array.isArray(rawTools)) {
    for (const entry of rawTools) {
      const toolName =
        typeof entry === "string"
          ? entry
          : entry && typeof entry === "object" && typeof (entry as { name?: unknown }).name === "string"
            ? (entry as { name: string }).name
            : "";
      if (!toolName) continue;
      const obj = entry && typeof entry === "object" ? (entry as { namespace?: unknown; exposure?: unknown }) : undefined;
      const exposure = typeof obj?.exposure === "string" ? obj.exposure : undefined;
      if (exposure === "hidden") continue;
      const namespace = typeof obj?.namespace === "string" ? obj.namespace.trim() : "";
      const nsNorm = namespace ? normalizeServerName(namespace.replace(/^mcp__/i, "")) : "";
      const parsed = stripToolServerPrefix(toolName);
      const srvNorm = parsed.server ? normalizeServerName(parsed.server) : "";
      if (nsNorm !== targetNorm && srvNorm !== targetNorm) continue;
      if (!toolsByName.has(toolName)) {
        toolsByName.set(toolName, {
          toolName,
          capability: canonicalizeArtesianCapability(toolName),
          ...(exposure ? { exposure } : {}),
        });
      }
    }
  }

  const tools = [...toolsByName.values()].sort((a, b) => a.toolName.localeCompare(b.toolName));
  const capabilities = [...new Set(tools.map((t) => t.capability))].sort();
  const available =
    !explicitlyUnavailable && (tools.length > 0 || (registeredInHost && !hasToolInspector));

  return {
    providerName: cleanProvider,
    available,
    registeredInHost,
    discoveredServers,
    tools,
    capabilities,
  };
}

function formatHostUnavailableDiagnostic(discovery: HostMcpDiscoveryResult): string {
  const seen = discovery.discoveredServers.length > 0
    ? ` Connected servers seen: ${discovery.discoveredServers.join(", ")}.`
    : " No MCP servers were reported by the host.";
  return `Artesian host-managed MCP provider "${discovery.providerName}" is unavailable.${seen} Connect or enable "${discovery.providerName}" in the Pi host (or unset ARTESIAN_PI_MCP_PROVIDER). Artesian did not spawn a bundled launcher or fall back to another backend or project.`;
}

export function boundText(text: string, maxChars: number = DEFAULT_BOUND_CHARS): string {
  if (maxChars <= 0) return "";
  const value = text ?? "";
  if (value.length <= maxChars) return value;
  if (maxChars <= 3) return value.slice(0, maxChars);
  return `${value.slice(0, maxChars - 3)}...`;
}

export function buildAnchorSetArgs(params: AnchorSetParams): string[] {
  return [
    "memory",
    "anchor",
    "set",
    "--current-task",
    params.currentTask,
    "--next-step",
    params.nextStep,
    // Omit --config when anchorRoot is used because config's [memory].root overrides --root in CLI.
    ...(params.anchorRoot
      ? ["--root", params.anchorRoot]
      : params.configPath
        ? ["--config", params.configPath]
        : []),
  ];
}

export function buildSessionCheckpointArgs(params: SessionCheckpointParams): string[] {
  return [
    "session",
    "checkpoint",
    "--agent-id",
    params.agentId || "pi",
    "--session",
    params.sessionId,
    "--current-task",
    params.currentTask,
    "--next-step",
    params.nextStep,
    ...(params.project ? ["--project", params.project] : []),
    ...(params.configPath ? ["--config", params.configPath] : []),
  ];
}

export function buildDreamArgs(params: DreamParams): string[] {
  return [
    "dream",
    "--out",
    params.outDir,
    ...(params.diary ? ["--diary"] : []),
    ...(params.configPath ? ["--config", params.configPath] : []),
  ];
}

function buildAnchorGetArgs(configPath?: string, anchorRoot?: string): string[] {
  return [
    "memory",
    "anchor",
    "get",
    ...(anchorRoot ? ["--root", anchorRoot] : configPath ? ["--config", configPath] : []),
  ];
}

function buildAnchorRecoverArgs(limit: number, configPath?: string): string[] {
  return [
    "memory",
    "anchor",
    "recover",
    "--limit",
    String(limit),
    ...(configPath ? ["--config", configPath] : []),
  ];
}

function resolveCliInvocation(
  binary: string,
  args: readonly string[],
): { command: string; args: string[] } {
  if (process.platform === "win32" && /\.(mjs|cjs|js)$/i.test(binary)) {
    return { command: process.execPath, args: [binary, ...args] };
  }
  return { command: binary, args: [...args] };
}

export function runArtesianCli(
  binary: string,
  args: readonly string[],
  timeoutMs: number = 5000,
  options?: { sessionId?: string },
): Promise<ArtesianCliResult> {
  const env: NodeJS.ProcessEnv = {
    ...process.env,
    ARTESIAN_HARNESS: process.env.ARTESIAN_HARNESS?.trim() || "pi",
  };
  const sessionId = options?.sessionId?.trim() || process.env.PI_SESSION_ID?.trim();
  if (sessionId) {
    env.PI_SESSION_ID = sessionId;
  }
  return new Promise((resolve) => {
    try {
      const invocation = resolveCliInvocation(binary, args);
      execFile(
        invocation.command,
        invocation.args,
        { timeout: timeoutMs, maxBuffer: DEFAULT_MAX_BUFFER, encoding: "utf8", env },
        (error, stdout) => {
          const out = typeof stdout === "string" ? stdout : "";
          if (error) {
            resolve({
              ok: false,
              stdout: out,
              error: error instanceof Error ? error.message : String(error),
            });
            return;
          }
          resolve({ ok: true, stdout: out });
        },
      );
    } catch (error) {
      resolve({
        ok: false,
        stdout: "",
        error: error instanceof Error ? error.message : String(error),
      });
    }
  });
}

function hasMeaningfulOutput(stdout: string): boolean {
  const trimmed = stdout.trim();
  if (!trimmed) return false;
  const lower = trimmed.toLowerCase();
  if (
    lower === "null" ||
    lower === "{}" ||
    lower === "[]" ||
    lower === "none" ||
    lower === "(none)" ||
    lower === "(none set)"
  ) {
    return false;
  }
  if (trimmed.startsWith("{") || trimmed.startsWith("[")) {
    try {
      const parsed: unknown = JSON.parse(trimmed);
      if (parsed === null) return false;
      if (Array.isArray(parsed) && parsed.length === 0) return false;
      if (typeof parsed === "object" && Object.keys(parsed).length === 0) return false;
    } catch {
      return true;
    }
  }
  return true;
}

function extractContentText(content: unknown): string {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content
    .map((part) => {
      if (part && typeof part === "object" && "type" in part && part.type === "text" && "text" in part) {
        return typeof part.text === "string" ? part.text : "";
      }
      return "";
    })
    .filter(Boolean)
    .join(" ");
}

function normalizeSnippet(text: string, maxChars: number = 240): string {
  const collapsed = text.replace(/\s+/g, " ").trim();
  return boundText(collapsed, maxChars);
}

const HOST_MAIL_HEADER_RE =
  /^(?:─{3,}|-{3,})\s*From:\s*\S+[^\n]*─{0,}\s*\n(?:\s*Subject:\s*([^\n]+)\n?)?/i;
const HOST_CONTEXT_CARRYOVER_RE =
  /^\[Conversation context carried over from[\s\S]*?\[End of prior conversation context\.[^\]]*\]\s*/i;
const HOST_ORCA_FIRST_RUN_RE =
  /^\[Orca:\s*you are in your first run\b[^\]]*\]\s*(?:##\s*First run[^\n]*(?:\n+- [^\n]*)+)?\s*/i;
const HOST_ORCA_HEADER_RE = /^\[(?:Orca|Host|System):[^\]]+\]\s*(?:<<<[\s\S]*?>>>\s*)?/i;
const HOST_SOUL_UPDATE_RE = /^\[Your SOUL\.md was updated;[^\]]*\]\s*/i;
const HOST_ORCA_AUTOMATION_RE = /^\[Orca sent this automation run\.[^\]]*\]\s*/i;
const HOST_FILE_CHANGE_RE =
  /^\[Your [^\]]+ changed outside this chat[^\]]*\](?:\n+(?:Added|Removed|Changed|Updated):\n<<<[\s\S]*?>>>|\n+(?:New|Changed|Removed|Updated):[^\n]*)*\s*/i;
const HOST_OPENBOT_TAG_RE = /^<openbot_[a-z_]+>[\s\S]*?<\/openbot_[a-z_]+>\s*/i;

const TRIVIAL_ACK_WORDS = new Set([
  "ok", "okay", "k", "kk", "yes", "yep", "yeah", "yea", "sure", "done", "thx", "thanks", "ty",
  "ок", "окей", "оки", "да", "ага", "угу", "подтверждаю", "принято", "хорошо", "ясно", "понял",
  "поняла", "понятно", "спс", "спасибо", "готово", "+", "++",
]);

/** True for brief confirmations/emoji reactions so anchors preserve the substantive task instead. */
export function isTrivialAck(text: string): boolean {
  const clean = (text ?? "").trim();
  if (!clean) return true;
  if (clean.length > 36) return false;
  if (!/[\p{L}\p{N}]/u.test(clean) && /\p{Extended_Pictographic}|[\u2600-\u27BF]/u.test(clean)) {
    return true;
  }
  const tokens = clean
    .toLowerCase()
    .split(/[\s,;:!?.…]+/)
    .filter(Boolean);
  return tokens.length >= 1 && tokens.length <= 3 && tokens.every((w) => TRIVIAL_ACK_WORDS.has(w));
}

/** True for host background/routine/watchdog envelopes that should never overwrite the task anchor. */
export function isNonAnchorPrompt(rawText: string): boolean {
  const clean = (rawText ?? "").trim();
  if (!clean) return true;
  if (/^NO_REPLY$/i.test(clean)) return true;
  return (
    /^Tidy-up:\s*tidy your memory\b/i.test(clean) ||
    /^Look around:\s*find what is waiting on your owner\b/i.test(clean) ||
    /^\[Orca sent this automation run\b/i.test(clean) ||
    /^\[Orca:\s*Item\b[^\]\n]*\bis\s+In progress\b/i.test(clean) ||
    /^\[Orca:\s*if you asked your owner a question\b/i.test(clean) ||
    /^\[(?:Routine|Automation):/i.test(clean)
  );
}

/** True when a session branch already has conversation messages or compactions loaded. */
export function hasConversationHistory(entries: readonly SessionEntry[] | undefined): boolean {
  if (!Array.isArray(entries) || entries.length === 0) return false;
  return entries.some((entry) => {
    if (!entry || typeof entry !== "object") return false;
    if (entry.type === "compaction") return true;
    if (entry.type === "message" && entry.message && "role" in entry.message) {
      const role = String(entry.message.role);
      return role === "user" || role === "assistant";
    }
    return false;
  });
}

/** Strip leading host-injected prompt wrappers and agent-mail headers so anchors hold the real task. */
export function stripHostPromptWrappers(rawText: string): string {
  const trimmed = (rawText ?? "").trim();
  if (!trimmed) return "";

  let out = trimmed;
  for (const sep of ["\n--- user reply ---\n", "\n--- current message ---\n"]) {
    const idx = out.lastIndexOf(sep);
    if (idx !== -1) {
      out = out.slice(idx + sep.length).trimStart();
    }
  }

  for (let i = 0; i < 16; i += 1) {
    const before = out;
    out = out
      .replace(HOST_CONTEXT_CARRYOVER_RE, "")
      .replace(HOST_ORCA_FIRST_RUN_RE, "")
      .replace(HOST_SOUL_UPDATE_RE, "")
      .replace(HOST_ORCA_AUTOMATION_RE, "")
      .replace(HOST_FILE_CHANGE_RE, "")
      .replace(HOST_ORCA_HEADER_RE, "")
      .replace(HOST_OPENBOT_TAG_RE, "")
      .trimStart();
    const mailMatch = HOST_MAIL_HEADER_RE.exec(out);
    if (mailMatch) {
      const subject = (mailMatch[1] || "").trim();
      const rest = out.slice(mailMatch[0].length).trimStart();
      out = subject && rest ? `${subject} — ${rest}` : subject || rest;
    }
    if (out === before) break;
  }

  const finalOut = out.trim();
  return finalOut || trimmed;
}

/** Extract clean Goal and Next Steps from a Pi compaction summary markdown block. */
export function summarizeCompactionEntry(
  summary?: string,
): { currentTask: string; nextStep: string } | undefined {
  const text = (summary ?? "").trim();
  if (!text) return undefined;
  const extractSection = (headingRe: RegExp): string => {
    const match = headingRe.exec(text);
    if (!match) return "";
    const after = text.slice(match.index + match[0].length);
    const nextHeading = /\n##\s+/.exec(after);
    const body = (nextHeading ? after.slice(0, nextHeading.index) : after).trim();
    return normalizeSnippet(body.replace(/^[-*]\s+/gm, ""), 240);
  };
  const goal = extractSection(/^##\s*Goal\b[^\n]*\n?/im) || normalizeSnippet(text, 240);
  const nextStep =
    extractSection(/^##\s*(?:Next Steps?|In Progress|Active)\b[^\n]*\n?/im) ||
    "Continue from compacted summary";
  if (!goal || isTrivialAck(goal)) return undefined;
  return { currentTask: goal, nextStep };
}

function summarizeBranchEntries(
  branchEntries: readonly SessionEntry[] | undefined,
  customInstructions?: string,
): { currentTask: string; nextStep: string } {
  const recent = (branchEntries ?? []).slice(-6);
  let lastUser = "";
  let lastAssistantOrSummary = "";
  let lastAny = "";

  for (const entry of recent) {
    if (!entry || typeof entry !== "object") continue;
    if (entry.type === "message" && entry.message) {
      const role = "role" in entry.message ? String(entry.message.role) : "";
      if (role === "toolResult") continue;
      const raw = extractContentText(entry.message.content);
      if (role === "user" && isNonAnchorPrompt(raw)) continue;
      const text = normalizeSnippet(role === "user" ? stripHostPromptWrappers(raw) : raw);
      if (!text) continue;
      lastAny = text;
      if (role === "user" && !isTrivialAck(text)) lastUser = text;
      else if (role === "assistant") lastAssistantOrSummary = text;
    } else if (entry.type === "compaction" || entry.type === "branch_summary") {
      const text = normalizeSnippet(entry.summary ?? "");
      if (text) {
        lastAny = text;
        lastAssistantOrSummary = text;
      }
    } else if (entry.type === "custom_message") {
      const text = normalizeSnippet(extractContentText(entry.content));
      if (text) lastAny = text;
    }
  }

  const hint = customInstructions ? normalizeSnippet(stripHostPromptWrappers(customInstructions)) : "";
  const currentTask = lastUser || hint || lastAny || "Pi session before compaction";
  const nextStep =
    lastAssistantOrSummary || hint || lastAny || "Resume from compacted Pi session context";

  return { currentTask, nextStep };
}

function summarizeAgentEndMessages(
  messages: unknown,
): { currentTask: string; nextStep: string } | undefined {
  if (!Array.isArray(messages) || messages.length === 0) return undefined;
  let lastUser = "";
  let lastAssistant = "";
  for (const msg of messages) {
    if (!msg || typeof msg !== "object") continue;
    const role = "role" in msg ? String((msg as { role?: unknown }).role) : "";
    const rawText = extractContentText((msg as { content?: unknown }).content);
    if (role === "user" && isNonAnchorPrompt(rawText)) continue;
    const snippet = normalizeSnippet(role === "user" ? stripHostPromptWrappers(rawText) : rawText);
    if (!snippet) continue;
    if (role === "user" && !isTrivialAck(snippet)) lastUser = snippet;
    else if (role === "assistant") lastAssistant = snippet;
  }
  if (!lastAssistant || /^no_reply$/i.test(lastAssistant.trim()) || !lastUser) return undefined;
  return {
    currentTask: lastUser,
    nextStep: lastAssistant,
  };
}

function spawnDetachedDream(binary: string, args: readonly string[]): void {
  try {
    const invocation = resolveCliInvocation(binary, args);
    const child = spawn(invocation.command, invocation.args, {
      detached: true,
      stdio: "ignore",
    });
    // Attach error handler so ENOENT never surfaces as an unhandled event.
    child.on("error", () => {});
    child.unref();
  } catch {
    // Fail-open when binary cannot be spawned.
  }
}

function buildStartupInvariantsArgs(configPath?: string): string[] {
  return [
    "memory",
    "context",
    "--tags-all",
    "invariant",
    "--limit",
    "5",
    "--index-chars",
    "1200",
    ...(configPath ? ["--config", configPath] : []),
    "invariant",
  ];
}

/** Strip noisy `artesian-session` raw checkpoint hits from CLI text/JSON output. */
export function filterSessionSnapshotsFromText(raw: string): string {
  const trimmed = (raw ?? "").trim();
  if (!trimmed) return "";
  if (trimmed.startsWith("{") || trimmed.startsWith("[")) {
    try {
      const parsed: unknown = JSON.parse(trimmed);
      if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
        const obj = { ...(parsed as Record<string, unknown>) };
        if (Array.isArray(obj.hits)) {
          obj.hits = obj.hits.filter((hit) => {
            if (!hit || typeof hit !== "object") return true;
            const h = hit as Record<string, unknown>;
            const tags = Array.isArray(h.tags) ? h.tags : [];
            const src = typeof h.source === "string" ? h.source : "";
            const nodeId = typeof h.node_id === "string" ? h.node_id : "";
            return (
              !tags.includes("artesian-session") &&
              src !== "artesian-session" &&
              !nodeId.startsWith("session:")
            );
          });
        }
        return JSON.stringify(obj, null, 2);
      }
    } catch {
      // Fall through to line-based TSV filtering.
    }
  }
  const kept = trimmed
    .split(/\r?\n/)
    .filter(
      (line) =>
        !line.includes("source=artesian-session") &&
        !/\tsession:[0-9a-f-]+/i.test(line) &&
        !line.startsWith("warning: stored metadata for collection"),
    );
  const joined = kept.join("\n").trim();
  // Drop header-only output when all hits were filtered out.
  if (!joined || /^(?:#\s*(?:scope_applied|memory\.find|index)\s*\n?|\{[^\n]*\}\s*\n?)+$/i.test(joined)) {
    return "";
  }
  return joined;
}

const EPHEMERAL_PATH_PATTERNS: readonly RegExp[] = [
  /(?:^|\/)tmp\//i,
  /^\/private\/tmp\//i,
  /^\/var\/folders\//i,
  /(?:^|\/)chat-scratch\//i,
  /(?:^|\/)agent-session-attachments\//i,
  /(?:^|\/)piaduct\/scratch\//i,
  /(?:^|\/)artesian\/(?:anchors|dreams)\//i,
  /\.(?:tmp|bak)$/i,
];

/** True for throwaway scratch/temp/attachment paths that should not snowball across compactions. */
export function isEphemeralCompactionPath(filePath: string): boolean {
  const normalized = (filePath ?? "").replace(/\\/g, "/").trim();
  if (!normalized) return true;
  return EPHEMERAL_PATH_PATTERNS.some((re) => re.test(normalized));
}

const ARCHIVED_NOTE = "\n\n[Older episodes archived in Artesian — query memory.find if needed.]";

/** Strip embedded file-list XML blocks and bound previous compaction summary size by active sections. */
export function boundPreviousSummary(
  summary: string,
  maxChars: number = DEFAULT_MAX_PREV_SUMMARY_CHARS,
): string {
  const cleaned = (summary ?? "")
    .replace(/<read-files>[\s\S]*?<\/read-files>/gi, "")
    .replace(/<modified-files>[\s\S]*?<\/modified-files>/gi, "")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
  if (!cleaned || cleaned.length <= maxChars) return cleaned;

  const sectionRe = /^##\s+([^\n]+)\n([\s\S]*?)(?=^##\s+|\s*$)/gm;
  const sections: Array<{ heading: string; block: string }> = [];
  let match: RegExpExecArray | null;
  while ((match = sectionRe.exec(cleaned)) !== null) {
    sections.push({ heading: match[1].trim(), block: match[0].trim() });
  }
  if (sections.length === 0) {
    const budget = Math.max(0, maxChars - ARCHIVED_NOTE.length);
    return `${cleaned.slice(0, budget).trimEnd()}${ARCHIVED_NOTE}`;
  }

  const priority = [
    /^goal\b/i,
    /^(?:active|in progress)\b/i,
    /^(?:decisions?|constraints?|key decisions?)\b/i,
    /^(?:next steps?|open)\b/i,
  ];
  const staleSectionRe = /^blocked\b/i;
  const selected = new Set<number>();
  const ordered: string[] = [];
  let total = 0;

  const tryAdd = (idx: number): void => {
    if (selected.has(idx)) return;
    const block = sections[idx].block;
    const nextLen = total + (ordered.length > 0 ? 2 : 0) + block.length;
    if (nextLen + ARCHIVED_NOTE.length <= maxChars) {
      selected.add(idx);
      ordered.push(block);
      total = nextLen;
    } else if (ordered.length === 0) {
      const budget = Math.max(0, maxChars - ARCHIVED_NOTE.length);
      selected.add(idx);
      ordered.push(block.slice(0, budget).trimEnd());
      total = budget;
    }
  };

  for (const re of priority) {
    for (let i = 0; i < sections.length; i += 1) {
      if (re.test(sections[i].heading)) tryAdd(i);
    }
  }
  for (let i = 0; i < sections.length; i += 1) {
    if (!staleSectionRe.test(sections[i].heading)) tryAdd(i);
  }
  if (ordered.length === 0) {
    for (let i = 0; i < sections.length; i += 1) {
      tryAdd(i);
    }
  }
  return `${ordered.join("\n\n")}${ARCHIVED_NOTE}`;
}

const SYNTHETIC_CUSTOM_TYPES = new Set([
  "artesian-session-anchor",
  "artesian-compaction-recovery",
  "artesian-prompt-recall",
]);

function isSyntheticCustomMessage(msg: unknown): boolean {
  if (!msg || typeof msg !== "object") return false;
  const customType = (msg as { customType?: unknown }).customType;
  return typeof customType === "string" && SYNTHETIC_CUSTOM_TYPES.has(customType);
}

/** Mutate Pi's CompactionPreparation in place to stop ephemeral file lists, self-echo, and summary snowballing. */
export function sanitizeCompactionPreparation(
  preparation: unknown,
  opts: { maxFiles?: number; maxPrevSummaryChars?: number } = {},
): { droppedFiles: number; droppedMessages: number; trimmedSummary: boolean } {
  let droppedFiles = 0;
  let droppedMessages = 0;
  let trimmedSummary = false;
  if (!preparation || typeof preparation !== "object") {
    return { droppedFiles, droppedMessages, trimmedSummary };
  }
  const prep = preparation as {
    previousSummary?: unknown;
    messagesToSummarize?: unknown;
    turnPrefixMessages?: unknown;
    fileOps?: { read?: unknown; written?: unknown; edited?: unknown };
  };
  const maxFiles = opts.maxFiles ?? DEFAULT_MAX_COMPACTION_FILES;
  const maxPrevSummaryChars = opts.maxPrevSummaryChars ?? DEFAULT_MAX_PREV_SUMMARY_CHARS;

  const pruneMessages = (list: unknown): void => {
    if (!Array.isArray(list)) return;
    for (let i = list.length - 1; i >= 0; i -= 1) {
      if (isSyntheticCustomMessage(list[i])) {
        list.splice(i, 1);
        droppedMessages += 1;
      }
    }
  };
  pruneMessages(prep.messagesToSummarize);
  pruneMessages(prep.turnPrefixMessages);

  const pruneSet = (target: unknown): void => {
    if (!(target instanceof Set)) return;
    const all = [...target];
    const kept: unknown[] = [];
    for (const item of all) {
      if (typeof item === "string" && isEphemeralCompactionPath(item)) {
        droppedFiles += 1;
        continue;
      }
      kept.push(item);
    }
    const capped = kept.length > maxFiles ? kept.slice(kept.length - maxFiles) : kept;
    if (kept.length > maxFiles) {
      droppedFiles += kept.length - maxFiles;
    }
    if (capped.length !== all.length) {
      target.clear();
      for (const item of capped) target.add(item);
    }
  };

  if (prep.fileOps && typeof prep.fileOps === "object") {
    pruneSet(prep.fileOps.read);
    pruneSet(prep.fileOps.written);
    pruneSet(prep.fileOps.edited);
  }

  if (typeof prep.previousSummary === "string" && prep.previousSummary.length > 0) {
    const bounded = boundPreviousSummary(prep.previousSummary, maxPrevSummaryChars);
    if (bounded.length < prep.previousSummary.length) {
      prep.previousSummary = bounded;
      trimmedSummary = true;
    }
  }

  return { droppedFiles, droppedMessages, trimmedSummary };
}

function parsePositiveInt(raw: string | undefined, fallback: number): number {
  const n = Number(raw);
  return Number.isFinite(n) && n >= 0 ? Math.floor(n) : fallback;
}

function formatStoredAnchor(anchor: {
  currentTask: string;
  nextStep: string;
  updatedAt: string;
  sessionId?: string | null;
}): string {
  return JSON.stringify(
    {
      current_task: anchor.currentTask,
      next_step: anchor.nextStep,
      session_id: anchor.sessionId ?? undefined,
      updated_at: anchor.updatedAt,
    },
    null,
    2,
  );
}

const PRIMARY_MEMORY_GUIDELINE =
  "Artesian (`artesian-memory` MCP) is the single durable memory store. Always pass `project` (never override `collection`) to `memory.find` / `memory.context` so the configured default collection is used. Pass `used_ids: [\"node:...\"]` on follow-up `memory.*` calls when recalled memories helped. Prefer `memory.revise` over duplicates and keep links strictly to the 8 curated predicates (`supersedes`, `contradicts`, `corroborates`, `extends`, `complements`, `derived_from`, `evidenced_by`, `part_of`). Do not write durable facts, runbooks, or task notes to local MEMORY.md or memory/*.md; treat host `## MEMORY.md` sections and `Tidy-up: tidy your memory` prompts as Artesian consolidation checks (`memory.store` durable facts only, `memory.learn` / `memory.skills` for reusable procedures, reply `NO_REPLY` if nothing new).";

export function buildPrimaryMemoryGuideline(
  discovery?: HostMcpDiscoveryResult,
): string | undefined {
  if (!discovery) return PRIMARY_MEMORY_GUIDELINE;
  if (!discovery.available) return undefined;
  if (discovery.capabilities.length === 0) {
    return `Artesian host-managed MCP provider \`${discovery.providerName}\` is connected, but no memory tools are currently exposed. Do not call unsupported Artesian tools or switch backends.`;
  }
  const caps = discovery.capabilities.map((cap) => `\`${cap}\``).join(", ");
  return `Artesian (\`${discovery.providerName}\` host-managed MCP) is the single durable memory store. Only use the exposed capabilities (${caps}); do not call unsupported Artesian tools or switch backends. Always pass \`project\` (never override \`collection\`) when supported, pass \`used_ids: ["node:..."]\` on follow-up \`memory.*\` calls when recalled memories helped, and keep links to the 8 curated predicates (\`supersedes\`, \`contradicts\`, \`corroborates\`, \`extends\`, \`complements\`, \`derived_from\`, \`evidenced_by\`, \`part_of\`).`;
}

export default function registerArtesian(pi: ExtensionAPI) {
  const bundledCli = fileURLToPath(new URL("../bin/artesian", import.meta.url));
  const binary =
    process.env.ARTESIAN_BIN?.trim() || (fs.existsSync(bundledCli) ? bundledCli : "artesian");
  const configPath = process.env.ARTESIAN_CONFIG?.trim() || undefined;
  const isSubagent = process.env.PIADUCT_SUBAGENT === "1";
  const hostMcpProvider = resolveHostMcpProvider(process.env);
  const cliAvailable = hostMcpProvider ? isArtesianCliAvailable(binary, process.env) : true;
  const agentId = resolveAgentId(process.env, process.cwd());
  const explicitProject = process.env.ARTESIAN_PROJECT?.trim();
  const suppliedBoundary = process.env.ARTESIAN_BOUNDARY_ID?.trim();
  let configDigest = "";
  if (configPath) {
    try {
      configDigest = createHash("sha256").update(fs.readFileSync(configPath)).digest("hex");
    } catch {
      // The CLI reports unavailable configurations.
    }
  }
  const protectedScope = Boolean(suppliedBoundary || explicitProject?.includes("/"));
  const parts = explicitProject?.split("/") ?? [];
  const namespaceBoundary = parts[1] && parts[2] === "work" && parts[3]
    ? `${parts[1]}:work:${parts[3]}`
    : parts[1] && (!parts[2] || parts[2] === "general" || parts[2] === "personal")
      ? `${parts[1]}:personal`
      : undefined;
  const boundaryId = suppliedBoundary || namespaceBoundary
    || ((explicitProject || configPath) ? JSON.stringify([configPath, configDigest, explicitProject]) : "legacy");
  const scopedCheckpoint = protectedScope && namespaceBoundary === boundaryId && Boolean(explicitProject);
  const anchorKey = (ctx?: SessionContext): AnchorKey => ({
    boundaryId,
    sessionId: ctx?.sessionManager?.getSessionId?.() || "pi-session",
    branch: process.env.ARTESIAN_BRANCH?.trim() || ctx?.sessionManager?.getSessionFile?.() || "default",
    agentId,
  });
  const anchorRoot = resolveScopedAnchorRoot(process.env, agentId);
  const stateDbPath = process.env.ARTESIAN_STATE_DB?.trim()
    || (protectedScope ? path.join(os.homedir(), ".artesian", "pi-state.db") : undefined);
  const store: ArtesianPiStateStore | undefined =
    !isSubagent && (!hostMcpProvider || cliAvailable) ? openPiStateStore(stateDbPath) : undefined;
  let notifiedHostMode = false;
  const maxCompactionFiles = parsePositiveInt(
    process.env.ARTESIAN_PI_MAX_COMPACTION_FILES,
    DEFAULT_MAX_COMPACTION_FILES,
  );
  const maxPrevSummaryChars = parsePositiveInt(
    process.env.ARTESIAN_PI_MAX_PREV_SUMMARY_CHARS,
    DEFAULT_MAX_PREV_SUMMARY_CHARS,
  );
  const dreamKeep = parsePositiveInt(process.env.ARTESIAN_DREAM_KEEP, DEFAULT_DREAM_KEEP);
  const dreamCooldownSec = parsePositiveInt(
    process.env.ARTESIAN_DREAM_COOLDOWN_SEC,
    store ? DEFAULT_DREAM_COOLDOWN_SEC : 0,
  );

  const flushOutbox = async (maxBatch: number = 5, timeoutMs: number = 15000): Promise<void> => {
    if (!store || (protectedScope && !scopedCheckpoint)) return;
    await store.flushSync(
      async (item: OutboxItem) => {
        if (item.kind !== "session_checkpoint") return { ok: true };
        const currentTask = typeof item.payload.currentTask === "string" ? item.payload.currentTask : "";
        const nextStep = typeof item.payload.nextStep === "string" ? item.payload.nextStep : "";
        if (!currentTask) return { ok: true };
        const res = await runArtesianCli(
          binary,
          buildSessionCheckpointArgs({
            sessionId: item.sessionId,
            agentId: item.agentId,
            currentTask,
            nextStep,
            configPath,
            project: scopedCheckpoint ? explicitProject : undefined,
          }),
          timeoutMs,
        );
        if (!res.ok) return { ok: false, error: res.error || "checkpoint failed" };
        try {
          const receipt = JSON.parse(res.stdout);
          if (receipt.key?.session_id === item.sessionId && receipt.handed_off_from === item.agentId
              && (!scopedCheckpoint || receipt.key?.user_id === parts[1]) && receipt.entry_count > 0) {
            const verifiedWrite = createHash("sha256").update(JSON.stringify([currentTask, nextStep])).digest("hex");
            return { ok: true, verifiedWrite };
          }
        } catch {
          // Other successful CLI responses do not certify a durable checkpoint.
        }
        return { ok: true };
      },
      { maxBatch, boundaryId },
    );
  };

  if (anchorRoot && !store && cliAvailable) {
    try {
      fs.mkdirSync(anchorRoot, { recursive: true, mode: 0o700 });
    } catch {
      // Fail-open when anchor root cannot be created.
    }
  }

  if (shouldRegisterMcp(process.env, process.argv)) {
    if (typeof pi.registerMcpServer !== "function") {
      throw new Error("Artesian requires Pi with native MCP support. Upgrade Pi and reload the package.");
    }

    const launcherPath = fileURLToPath(new URL("../bin/artesian-mcp", import.meta.url));
    pi.registerMcpServer("artesian-memory", {
      ...resolvePluginMcpCommand(process.platform, launcherPath, process.env),
      description: "Manage project memory with Artesian.",
      exposure: "deferred",
      toolExposure: {
        "memory.find": "direct",
        "memory.context": "direct",
        "memory.store": "direct",
        "memory.skills": "direct",
        "memory.learn": "direct",
      },
    });
  }

  if (typeof pi.on === "function" && !isSubagent && process.env.ARTESIAN_PI_LIFECYCLE !== "0") {
    const queueScope = resolveCandidateQueueScope({ env: process.env, cwd: process.cwd() });

    pi.on("before_agent_start" as any, async (event: unknown, ctx?: SessionContext) => {
      if (process.env.ARTESIAN_PI_PRIMARY_MEMORY === "1") {
        const guidelines = (event as { systemPromptOptions?: { promptGuidelines?: unknown } })
          ?.systemPromptOptions?.promptGuidelines;
        if (Array.isArray(guidelines)) {
          const guideline = hostMcpProvider
            ? buildPrimaryMemoryGuideline(discoverHostMcpProvider(pi, hostMcpProvider))
            : buildPrimaryMemoryGuideline();
          if (guideline && !guidelines.includes(guideline)) {
            guidelines.push(guideline);
          }
        }
      }
      if (!cliAvailable || process.env.ARTESIAN_PI_PROMPT_RECALL === "0") return;
      const rawPrompt = extractContentText(
        (event as { prompt?: unknown; userMessage?: unknown; message?: unknown })?.prompt ??
          (event as { userMessage?: unknown })?.userMessage ??
          (event as { message?: { content?: unknown } })?.message?.content,
      );
      const cleanedPrompt = stripHostPromptWrappers(rawPrompt);
      if (!cleanedPrompt || isTrivialAck(cleanedPrompt) || isNonAnchorPrompt(cleanedPrompt)) return;
      if (queueScope) {
        try {
          appendScopedCandidate({
            scope: queueScope,
            event: "before_agent_start",
            content: cleanedPrompt,
            sessionId: ctx?.sessionManager?.getSessionId?.(),
          });
        } catch {
          // Fail-open when candidate queue cannot be written.
        }
      }
      const timeoutMs = parsePositiveInt(
        process.env.ARTESIAN_PI_RECALL_TIMEOUT_MS,
        DEFAULT_PROMPT_RECALL_TIMEOUT_MS,
      );
      const recallProject = explicitProject || queueScope?.project;
      const recallRes = await runArtesianCli(
        binary,
        buildPromptRecallArgs(cleanedPrompt, configPath, recallProject),
        timeoutMs,
        { sessionId: ctx?.sessionManager?.getSessionId?.() },
      );
      if (!recallRes.ok) return;
      const bounded = formatBoundedRecall(recallRes.stdout, DEFAULT_PROMPT_RECALL_MAX_TOKENS);
      if (!bounded) return;
      if (typeof pi.sendMessage === "function") {
        pi.sendMessage({
          customType: "artesian-prompt-recall",
          content: bounded,
          display: false,
        });
      }
    });

    pi.on("session_start", async (event, ctx) => {
      if (event?.reason !== "startup" && event?.reason !== "resume") return;
      if (hostMcpProvider) {
        const discovery = discoverHostMcpProvider(pi, hostMcpProvider);
        if (!discovery.available) {
          if (ctx?.hasUI !== false && typeof ctx?.ui?.notify === "function") {
            ctx.ui.notify(formatHostUnavailableDiagnostic(discovery), "warning");
          }
          return;
        }
        if (!cliAvailable) {
          if (!notifiedHostMode && ctx?.hasUI !== false && typeof ctx?.ui?.notify === "function") {
            notifiedHostMode = true;
            const capsText = discovery.capabilities.length > 0
              ? discovery.capabilities.join(", ")
              : "none";
            ctx.ui.notify(
              `Artesian bound to host-managed MCP provider "${discovery.providerName}" (capabilities: ${capsText}). CLI-dependent lifecycle operations (anchors, checkpoints, invariants, dream) are disabled because "${binary}" is unavailable.`,
              "info",
            );
          }
          return;
        }
      }
      const branch = ctx?.sessionManager?.getBranch?.();
      const shouldInjectAnchor = event.reason === "startup" && !hasConversationHistory(branch);

      if (store && store.pendingOutboxCount() > 0) {
        void flushOutbox(5, 8000).catch(() => {});
      }
      if (!shouldInjectAnchor) return;

      const loadInvariants =
        process.env.ARTESIAN_PI_PRIMARY_MEMORY === "1" &&
        process.env.ARTESIAN_PI_STARTUP_INVARIANTS !== "0";

      const key = anchorKey(ctx);
      const localAnchor = store?.getAnchor(key) ?? null;
      const [anchorRes, invariantsRes] = await Promise.all([
        localAnchor || protectedScope
          ? Promise.resolve(undefined)
          : runArtesianCli(binary, buildAnchorGetArgs(configPath, anchorRoot), 3000),
        loadInvariants
          ? runArtesianCli(binary, buildStartupInvariantsArgs(configPath), 3000)
          : Promise.resolve(undefined),
      ]);
      const parts: string[] = [];
      if (localAnchor) {
        parts.push(boundText(formatStoredAnchor(localAnchor), DEFAULT_BOUND_CHARS));
      } else if (anchorRes?.ok && hasMeaningfulOutput(anchorRes.stdout)) {
        parts.push(boundText(anchorRes.stdout.trim(), DEFAULT_BOUND_CHARS));
        if (store) {
          try {
            const parsed = JSON.parse(anchorRes.stdout.trim()) as {
              current_task?: string;
              next_step?: string;
            };
            if (parsed.current_task && parsed.next_step) {
              store.upsertAnchor({
                ...key,
                currentTask: parsed.current_task,
                nextStep: parsed.next_step,
              });
            }
          } catch {
            // Leave SQLite unseeded when legacy anchor stdout is non-JSON.
          }
        }
      }
      if (invariantsRes?.ok && hasMeaningfulOutput(invariantsRes.stdout)) {
        const cleaned = filterSessionSnapshotsFromText(invariantsRes.stdout);
        if (cleaned) {
          parts.push(`## Artesian Invariants\n${boundText(cleaned, 1200)}`);
        }
      }
      if (parts.length > 0 && typeof pi.sendMessage === "function") {
        pi.sendMessage({
          customType: "artesian-session-anchor",
          content: boundText(parts.join("\n\n"), COMPACTION_BOUND_CHARS),
          display: false,
        });
      }
    });

    if (cliAvailable && (store || anchorRoot || process.env.ARTESIAN_ANCHOR_ON_AGENT_END === "1")) {
      pi.on("agent_end" as any, async (event: unknown, ctx?: { sessionManager?: { getSessionId?: () => string } }) => {
        const summary = summarizeAgentEndMessages((event as { messages?: unknown })?.messages);
        if (!summary) return;
        if (queueScope) {
          try {
            appendScopedCandidate({
              scope: queueScope,
              event: "agent_end",
              content: `${summary.currentTask}\n${summary.nextStep}`,
              sessionId: ctx?.sessionManager?.getSessionId?.(),
            });
          } catch {
            // Fail-open when candidate queue cannot be written.
          }
        }
        if (store) {
          store.upsertAnchor({
            ...anchorKey(ctx),
            currentTask: summary.currentTask,
            nextStep: summary.nextStep,
          });
          if (store.pendingOutboxCount() > 0) {
            void flushOutbox(2, 5000).catch(() => {});
          }
          return;
        }
        if (protectedScope) return;
        await runArtesianCli(
          binary,
          buildAnchorSetArgs({
            currentTask: summary.currentTask,
            nextStep: summary.nextStep,
            configPath,
            anchorRoot,
          }),
          3000,
        );
      });
    }

    pi.on("session_before_compact", async (event, ctx) => {
      const key = anchorKey(ctx);
      const progress = store?.getCompactionProgress(key);
      if (progress && progress.compaction_epoch - progress.last_progress_epoch >= MAX_STAGNANT_COMPACTIONS) {
        return compactionFailure(pi, ctx, progress, "compaction_livelock");
      }
      if (!compactionFits(event, ctx)) {
        return compactionFailure(pi, ctx, progress ?? { compaction_epoch: 0, last_progress_epoch: 0 }, "working_set_infeasible");
      }
      sanitizeCompactionPreparation(event?.preparation, {
        maxFiles: maxCompactionFiles,
        maxPrevSummaryChars,
      });
      if (!cliAvailable) return;

      const { currentTask, nextStep } = summarizeBranchEntries(
        event?.branchEntries,
        event?.customInstructions,
      );
      const sessionId = ctx?.sessionManager?.getSessionId?.() || "pi-session";

      if (store) {
        // Save the hot local anchor for crash safety; Qdrant checkpoint syncs once in session_compact after distillation.
        store.upsertAnchor({ ...key, currentTask, nextStep });
      } else if (!protectedScope) {
        await runArtesianCli(
          binary,
          buildAnchorSetArgs({ currentTask, nextStep, configPath, anchorRoot }),
          3000,
        );
        await runArtesianCli(
          binary,
          buildSessionCheckpointArgs({ sessionId, agentId, currentTask, nextStep, configPath }),
          15000,
        );
      }

      if (process.env.ARTESIAN_DREAM_ON_COMPACT === "1") {
        const allowed = store ? store.shouldRunDream(agentId, dreamCooldownSec) : true;
        if (allowed) {
          const stamp = new Date().toISOString().replace(/[:.]/g, "-");
          const baseDir = process.env.ARTESIAN_DREAM_DIR?.trim() || path.join(os.tmpdir(), "artesian-dreams");
          const outDir = path.join(baseDir, stamp);
          spawnDetachedDream(binary, buildDreamArgs({ outDir, configPath, diary: true }));
          store?.recordDream({ agentId, outDir });
          if (dreamKeep > 0) {
            pruneDreamDirectories(baseDir, dreamKeep);
          }
        }
      }
    });

    if (store) {
      pi.on("session_compact_failed", (event, ctx) => {
        if (event.aborted) return;
        const key = anchorKey(ctx);
        const current = store.getCompactionProgress(key);
        if (current.compaction_epoch - current.last_progress_epoch >= MAX_STAGNANT_COMPACTIONS) return;
        const progress = store.advanceCompaction(key, "");
        if (progress.compaction_epoch - progress.last_progress_epoch >= MAX_STAGNANT_COMPACTIONS) {
          compactionFailure(pi, ctx, progress, "compaction_livelock");
        }
      });
    }

    pi.on("session_compact", async (event, ctx) => {
      if (!cliAvailable) return;
      const compactEntry = (event as {
        compactionEntry?: { summary?: string; tokensBefore?: number };
      })?.compactionEntry;
      const compactSummaryText = compactEntry?.summary;
      const distilled = summarizeCompactionEntry(compactSummaryText);
      const sessionId = ctx?.sessionManager?.getSessionId?.() || "pi-session";
      if (distilled && queueScope) {
        try {
          appendScopedCandidate({
            scope: queueScope,
            event: "session_compact",
            content: `${distilled.currentTask}\n${distilled.nextStep}`,
            sessionId,
          });
        } catch {
          // Fail-open when candidate queue cannot be written.
        }
      }

      if (store) {
        const key = anchorKey(ctx);
        const epoch = store.advanceCompaction(key, compactSummaryText ?? "");
        if (distilled) {
          store.upsertAnchor({
            ...key,
            currentTask: distilled.currentTask,
            nextStep: distilled.nextStep,
          });
        }
        const localAnchor = store.getAnchor(key);
        const goal = distilled?.currentTask ?? localAnchor?.currentTask ?? "";
        const nextStep = distilled?.nextStep ?? localAnchor?.nextStep ?? "";
        const compactionId = goal
          ? store.recordCompaction({
              agentId,
              sessionId,
              tokensBefore:
                typeof compactEntry?.tokensBefore === "number" ? compactEntry.tokensBefore : null,
              summaryChars: typeof compactSummaryText === "string" ? compactSummaryText.length : null,
              goal,
              nextStep,
            })
          : null;

        if (distilled && (!protectedScope || scopedCheckpoint)) {
          store.enqueueSync({
            ...key,
            kind: "session_checkpoint",
            sessionId,
            payload: {
              epoch: epoch.compaction_epoch,
              currentTask: distilled.currentTask,
              nextStep: distilled.nextStep,
              ...(compactionId !== null ? { compactionId } : {}),
            },
          });
          await flushOutbox(3, 8000);
        }
        const progress = store.getCompactionProgress(key);
        if (progress.compaction_epoch - progress.last_progress_epoch >= MAX_STAGNANT_COMPACTIONS) {
          compactionFailure(pi, ctx, progress, "compaction_livelock");
          return;
        }
        // Pi already injects the compacted summary; echo only when explicitly opted in.
        if (
          process.env.ARTESIAN_PI_EMIT_COMPACTION_ECHO === "1" &&
          localAnchor &&
          typeof pi.sendMessage === "function"
        ) {
          pi.sendMessage({
            customType: "artesian-compaction-recovery",
            content: boundText(formatStoredAnchor(localAnchor), COMPACTION_BOUND_CHARS),
            display: false,
          });
        }
        if (ctx?.hasUI !== false && typeof ctx?.ui?.notify === "function") {
          ctx.ui.notify("Artesian compaction saved (local SQLite).", "info");
        }
        return;
      }

      if (protectedScope) return;
      if (distilled) {
        await Promise.all([
          runArtesianCli(
            binary,
            buildAnchorSetArgs({
              currentTask: distilled.currentTask,
              nextStep: distilled.nextStep,
              configPath,
              anchorRoot,
            }),
            3000,
          ),
          runArtesianCli(
            binary,
            buildSessionCheckpointArgs({
              sessionId,
              agentId,
              currentTask: distilled.currentTask,
              nextStep: distilled.nextStep,
              configPath,
            }),
            15000,
          ),
        ]);
      }

      const [recoverRes, localAnchorRes] = await Promise.all([
        runArtesianCli(binary, buildAnchorRecoverArgs(6, configPath), 15000),
        anchorRoot ? runArtesianCli(binary, buildAnchorGetArgs(configPath, anchorRoot), 3000) : Promise.resolve(undefined),
      ]);
      const parts: string[] = [];
      if (localAnchorRes?.ok && hasMeaningfulOutput(localAnchorRes.stdout)) {
        parts.push(localAnchorRes.stdout.trim());
      }
      if (recoverRes.ok && hasMeaningfulOutput(recoverRes.stdout)) {
        let recoverText = filterSessionSnapshotsFromText(recoverRes.stdout.trim());
        try {
          const parsed = JSON.parse(recoverText) as { anchor?: { current_task?: string }; hits?: unknown[] };
          if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
            const task = parsed.anchor?.current_task?.trim() || "";
            if (anchorRoot || !task || isTrivialAck(task) || task === "probe") {
              delete parsed.anchor;
            }
            const hasHits = Array.isArray(parsed.hits) && parsed.hits.length > 0;
            recoverText = parsed.anchor || hasHits ? JSON.stringify(parsed, null, 2) : "";
          }
        } catch {
          // Keep plain-text CLI output as-is
        }
        if (recoverText && (!parts[0] || !recoverText.includes(parts[0]))) {
          parts.push(recoverText);
        }
      }
      if (parts.length === 0) return;
      if (typeof pi.sendMessage === "function") {
        pi.sendMessage({
          customType: "artesian-compaction-recovery",
          content: boundText(parts.join("\n\n"), COMPACTION_BOUND_CHARS),
          display: false,
        });
      }
      if (ctx?.hasUI !== false && typeof ctx?.ui?.notify === "function") {
        ctx.ui.notify("Artesian compaction recovery loaded.", "info");
      }
    });

    if (store) {
      pi.on("session_shutdown" as any, () => {
        store.close();
      });
    }
  }

  if (typeof pi.registerCommand === "function" && !isSubagent) {
    pi.registerCommand("memory-anchor", {
      description: "Inspect the current Artesian session memory anchor (read-only).",
      handler: async (_args, ctx) => {
        if (hostMcpProvider && !cliAvailable) {
          const discovery = discoverHostMcpProvider(pi, hostMcpProvider);
          const msg = !discovery.available
            ? formatHostUnavailableDiagnostic(discovery)
            : `Artesian host-managed MCP provider "${discovery.providerName}" is active (capabilities: ${discovery.capabilities.join(", ") || "none"}). CLI-dependent anchor and lifecycle operations are disabled because "${binary}" is unavailable.`;
          if (ctx?.hasUI !== false && typeof ctx?.ui?.notify === "function") {
            ctx.ui.notify(boundText(msg, DEFAULT_BOUND_CHARS), discovery.available ? "info" : "warning");
          }
          return;
        }
        if (store) {
          const stats = store.getStats(anchorKey(ctx));
          if (stats.anchor) {
            const payload = {
              anchor: stats.anchor,
              compactions: stats.compactionCount,
              pending_outbox: stats.pendingOutbox,
              last_dream_at: stats.lastDreamAt,
            };
            if (ctx?.hasUI !== false && typeof ctx?.ui?.notify === "function") {
              ctx.ui.notify(boundText(JSON.stringify(payload, null, 2), DEFAULT_BOUND_CHARS), "info");
            }
            return;
          }
        }
        if (protectedScope) return;
        const result = await runArtesianCli(binary, buildAnchorGetArgs(configPath, anchorRoot), 3000);
        if (!result.ok) {
          if (ctx?.hasUI !== false && typeof ctx?.ui?.notify === "function") {
            ctx.ui.notify(
              `Artesian anchor unavailable: ${result.error || "command failed"}`,
              "warning",
            );
          }
          return;
        }
        const message = hasMeaningfulOutput(result.stdout)
          ? boundText(result.stdout.trim(), DEFAULT_BOUND_CHARS)
          : "No Artesian session anchor set.";
        if (ctx?.hasUI !== false && typeof ctx?.ui?.notify === "function") {
          ctx.ui.notify(message, "info");
        }
      },
    });
  }
}
