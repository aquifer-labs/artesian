#!/usr/bin/env node
// SPDX-License-Identifier: Apache-2.0
// Cross-platform launcher for Artesian plugin Python scripts (avoids POSIX shebangs and Windows Store stubs).

import { spawn, spawnSync } from "node:child_process";
import { dirname, join } from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";

const ALLOWED_SCRIPTS = new Set(["artesian-mcp", "artesian"]);
const VERSION_CHECK =
  "import sys; raise SystemExit(0 if sys.version_info >= (3, 9) else 1)";

function resolvePython(isWindows) {
  const override = (process.env.ARTESIAN_PYTHON || "").trim();
  if (override) {
    return [override, []];
  }
  if (!isWindows) {
    return ["python3", []];
  }
  const candidates = [
    ["py", ["-3"]],
    ["python", []],
    ["python3", []],
  ];
  for (const [cmd, prefix] of candidates) {
    const probe = spawnSync(cmd, [...prefix, "-c", VERSION_CHECK], {
      stdio: "ignore",
      windowsHide: true,
    });
    if (probe.status === 0) {
      return [cmd, prefix];
    }
  }
  return null;
}

function main() {
  const [, , scriptName, ...scriptArgs] = process.argv;
  if (!scriptName || !ALLOWED_SCRIPTS.has(scriptName)) {
    process.stderr.write(
      "artesian plugin: usage: run-launcher.mjs <artesian-mcp|artesian> [args...]\n"
    );
    process.exit(2);
  }

  const isWindows = process.platform === "win32";
  const binDir = dirname(fileURLToPath(import.meta.url));
  const scriptPath = join(binDir, scriptName);
  const resolved = resolvePython(isWindows);
  if (!resolved) {
    process.stderr.write(
      `artesian plugin: Python 3.9+ is required to run ${scriptName}\n`
    );
    process.exit(1);
  }

  const [pythonCmd, pythonPrefix] = resolved;
  const child = spawn(pythonCmd, [...pythonPrefix, scriptPath, ...scriptArgs], {
    stdio: "inherit",
    windowsHide: isWindows,
  });

  const forwardSignal = (sig) => {
    if (child.exitCode === null && child.signalCode === null) {
      try {
        child.kill(sig);
      } catch {
        // Child may have already exited.
      }
    }
  };
  process.on("SIGINT", () => forwardSignal("SIGINT"));
  process.on("SIGTERM", () => forwardSignal("SIGTERM"));

  child.on("error", (error) => {
    process.stderr.write(`artesian plugin: failed to start ${pythonCmd}: ${error.message}\n`);
    process.exit(1);
  });

  child.on("exit", (code, signal) => {
    if (signal) {
      if (!isWindows) {
        process.kill(process.pid, signal);
        return;
      }
      process.exit(1);
    }
    process.exit(code ?? 1);
  });
}

main();
