// SPDX-License-Identifier: Apache-2.0
import { execFile, spawn } from "node:child_process";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import type { ExtensionAPI, SessionEntry } from "@earendil-works/pi-coding-agent";

const DEFAULT_MAX_BUFFER = 1024 * 1024;
const DEFAULT_BOUND_CHARS = 1600;
const COMPACTION_BOUND_CHARS = 2400;

export interface ArtesianCliResult {
  ok: boolean;
  stdout: string;
  error?: string;
}

export interface AnchorSetParams {
  currentTask: string;
  nextStep: string;
  configPath?: string;
}

export interface SessionCheckpointParams {
  sessionId: string;
  currentTask: string;
  nextStep: string;
  configPath?: string;
}

export interface DreamParams {
  outDir: string;
  configPath?: string;
}

export function shouldRegisterMcp(
  env: Record<string, string | undefined> = process.env,
  argv: readonly string[] = process.argv,
): boolean {
  if (env.PIADUCT_SUBAGENT === "1") return false;
  if (env.ARTESIAN_PI_NO_MCP === "1") return false;
  if (argv.includes("--no-mcp")) return false;
  return true;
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
    ...(params.configPath ? ["--config", params.configPath] : []),
  ];
}

export function buildSessionCheckpointArgs(params: SessionCheckpointParams): string[] {
  return [
    "session",
    "checkpoint",
    "--agent-id",
    "pi",
    "--session",
    params.sessionId,
    "--current-task",
    params.currentTask,
    "--next-step",
    params.nextStep,
    ...(params.configPath ? ["--config", params.configPath] : []),
  ];
}

export function buildDreamArgs(params: DreamParams): string[] {
  return [
    "dream",
    "--out",
    params.outDir,
    ...(params.configPath ? ["--config", params.configPath] : []),
  ];
}

function buildAnchorGetArgs(configPath?: string): string[] {
  return [
    "memory",
    "anchor",
    "get",
    ...(configPath ? ["--config", configPath] : []),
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

export function runArtesianCli(
  binary: string,
  args: readonly string[],
  timeoutMs: number = 5000,
): Promise<ArtesianCliResult> {
  return new Promise((resolve) => {
    try {
      execFile(
        binary,
        [...args],
        { timeout: timeoutMs, maxBuffer: DEFAULT_MAX_BUFFER, encoding: "utf8" },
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
      const text = normalizeSnippet(extractContentText(entry.message.content));
      if (!text) continue;
      lastAny = text;
      if (role === "user") lastUser = text;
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

  const hint = customInstructions ? normalizeSnippet(customInstructions) : "";
  const currentTask = lastUser || hint || lastAny || "Pi session before compaction";
  const nextStep =
    lastAssistantOrSummary || hint || lastAny || "Resume from compacted Pi session context";

  return { currentTask, nextStep };
}

function spawnDetachedDream(binary: string, args: readonly string[]): void {
  try {
    const child = spawn(binary, [...args], {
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

const PRIMARY_MEMORY_GUIDELINE =
  "Artesian (`artesian-memory` MCP) is the single durable memory store. Do not write durable facts, runbooks, or task notes to local MEMORY.md or memory/*.md files; use memory.find / memory.context to recall and memory.store to persist.";

export default function registerArtesian(pi: ExtensionAPI) {
  const binary = process.env.ARTESIAN_BIN?.trim() || "artesian";
  const configPath = process.env.ARTESIAN_CONFIG?.trim() || undefined;
  const isSubagent = process.env.PIADUCT_SUBAGENT === "1";

  if (shouldRegisterMcp(process.env, process.argv)) {
    if (typeof pi.registerMcpServer !== "function") {
      throw new Error("Artesian requires Pi with native MCP support. Upgrade Pi and reload the package.");
    }

    pi.registerMcpServer("artesian-memory", {
      command: fileURLToPath(new URL("../bin/artesian-mcp", import.meta.url)),
      description: "Manage project memory with Artesian.",
      exposure: "deferred",
      toolExposure: {
        "memory.find": "direct",
        "memory.context": "direct",
        "memory.store": "direct",
      },
    });
  }

  if (typeof pi.on === "function" && !isSubagent && process.env.ARTESIAN_PI_PRIMARY_MEMORY === "1") {
    pi.on("before_agent_start" as any, async (event: unknown) => {
      const guidelines = (event as { systemPromptOptions?: { promptGuidelines?: unknown } })
        ?.systemPromptOptions?.promptGuidelines;
      if (Array.isArray(guidelines) && !guidelines.includes(PRIMARY_MEMORY_GUIDELINE)) {
        guidelines.push(PRIMARY_MEMORY_GUIDELINE);
      }
    });
  }

  if (typeof pi.on === "function" && !isSubagent && process.env.ARTESIAN_PI_LIFECYCLE !== "0") {
    pi.on("session_start", async (event) => {
      if (event?.reason !== "startup" && event?.reason !== "resume") return;
      const result = await runArtesianCli(binary, buildAnchorGetArgs(configPath), 3000);
      if (!result.ok || !hasMeaningfulOutput(result.stdout)) return;
      if (typeof pi.sendMessage === "function") {
        pi.sendMessage({
          customType: "artesian-session-anchor",
          content: boundText(result.stdout.trim(), DEFAULT_BOUND_CHARS),
          display: false,
        });
      }
    });

    pi.on("session_before_compact", async (event, ctx) => {
      const { currentTask, nextStep } = summarizeBranchEntries(
        event?.branchEntries,
        event?.customInstructions,
      );
      const sessionId = ctx?.sessionManager?.getSessionId?.() || "pi-session";

      await runArtesianCli(
        binary,
        buildAnchorSetArgs({ currentTask, nextStep, configPath }),
        5000,
      );
      await runArtesianCli(
        binary,
        buildSessionCheckpointArgs({ sessionId, currentTask, nextStep, configPath }),
        5000,
      );

      if (process.env.ARTESIAN_DREAM_ON_COMPACT === "1") {
        const stamp = new Date().toISOString().replace(/[:.]/g, "-");
        const outDir =
          process.env.ARTESIAN_DREAM_DIR?.trim() ||
          path.join(os.tmpdir(), "artesian-dreams", stamp);
        spawnDetachedDream(binary, buildDreamArgs({ outDir, configPath }));
      }
    });

    pi.on("session_compact", async (_event, ctx) => {
      const result = await runArtesianCli(
        binary,
        buildAnchorRecoverArgs(6, configPath),
        5000,
      );
      if (!result.ok || !hasMeaningfulOutput(result.stdout)) return;
      if (typeof pi.sendMessage === "function") {
        pi.sendMessage({
          customType: "artesian-compaction-recovery",
          content: boundText(result.stdout.trim(), COMPACTION_BOUND_CHARS),
          display: false,
        });
      }
      if (ctx?.hasUI !== false && typeof ctx?.ui?.notify === "function") {
        ctx.ui.notify("Artesian compaction recovery loaded.", "info");
      }
    });
  }

  if (typeof pi.registerCommand === "function" && !isSubagent) {
    pi.registerCommand("memory-anchor", {
      description: "Inspect the current Artesian session memory anchor (read-only).",
      handler: async (_args, ctx) => {
        const result = await runArtesianCli(binary, buildAnchorGetArgs(configPath), 3000);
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
