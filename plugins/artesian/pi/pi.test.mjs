// SPDX-License-Identifier: Apache-2.0
import assert from "node:assert/strict";
import { chmod, mkdtemp, readdir, readFile, rm, stat, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

const root = new URL("../../../", import.meta.url);
const manifest = JSON.parse(await readFile(new URL("package.json", root), "utf8"));
const [extension] = manifest.pi.extensions;
const mod = await import(new URL(extension, root));
const {
  default: register,
  shouldRegisterMcp,
  boundText,
  resolveAgentId,
  resolveScopedAnchorRoot,
  buildAnchorSetArgs,
  buildSessionCheckpointArgs,
  buildDreamArgs,
  runArtesianCli,
  stripHostPromptWrappers,
  isNonAnchorPrompt,
  hasConversationHistory,
  isTrivialAck,
  summarizeCompactionEntry,
  filterSessionSnapshotsFromText,
  isEphemeralCompactionPath,
  boundPreviousSummary,
  sanitizeCompactionPreparation,
  resolveHostMcpProvider,
  resolvePluginMcpCommand,
  canonicalizeArtesianCapability,
  isArtesianCliAvailable,
  discoverHostMcpProvider,
  buildPrimaryMemoryGuideline,
  computeCandidateScopeHash,
  parseArtesianConfigScope,
  resolveActiveConfigPath,
  resolveCandidateQueuePath,
  resolveCandidateQueueScope,
  isSecretOrUncertain,
  detectCandidateSalience,
  appendScopedCandidate,
  formatBoundedRecall,
  buildPromptRecallArgs,
} = mod;
const stateMod = await import(new URL("./plugins/artesian/pi/state-store.ts", root));
const { pruneDreamDirectories } = stateMod;

async function rmTempDir(dir) {
  await rm(dir, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 });
}

function withEnv(overrides, fn) {
  const previous = {};
  for (const key of Object.keys(overrides)) {
    previous[key] = Object.prototype.hasOwnProperty.call(process.env, key)
      ? process.env[key]
      : undefined;
    if (overrides[key] === undefined) {
      delete process.env[key];
    } else {
      process.env[key] = overrides[key];
    }
  }
  const restore = () => {
    for (const key of Object.keys(overrides)) {
      if (previous[key] === undefined) {
        delete process.env[key];
      } else {
        process.env[key] = previous[key];
      }
    }
  };
  try {
    const result = fn();
    if (result && typeof result.then === "function") {
      return result.finally(restore);
    }
    restore();
    return result;
  } catch (err) {
    restore();
    throw err;
  }
}

function createMockPi() {
  const mcpServers = [];
  const handlers = new Map();
  const commands = new Map();
  const messages = [];

  const pi = {
    registerMcpServer(name, config) {
      mcpServers.push({ name, config });
    },
    on(event, handler) {
      if (!handlers.has(event)) handlers.set(event, []);
      handlers.get(event).push(handler);
      return () => {};
    },
    registerCommand(name, options) {
      commands.set(name, options);
    },
    sendMessage(message) {
      messages.push(message);
    },
  };

  return { pi, mcpServers, handlers, commands, messages };
}

test("the Pi package defers discovery except for direct find, context, store, skills, and learn", () => {
  const registrations = [];
  withEnv(
    { PIADUCT_SUBAGENT: undefined, ARTESIAN_PI_NO_MCP: undefined },
    () => {
      register({ registerMcpServer: (name, config) => registrations.push({ name, config }) });
    },
  );
  assert.equal(registrations.length, 1);
  const [{ name, config }] = registrations;
  assert.equal(name, "artesian-memory");
  const expectedCmd = resolvePluginMcpCommand(
    process.platform,
    fileURLToPath(new URL("plugins/artesian/bin/artesian-mcp", root)),
    process.env,
  );
  assert.equal(config.command, expectedCmd.command);
  if ("args" in expectedCmd) {
    assert.deepEqual(config.args, expectedCmd.args);
  }
  assert.equal(config.exposure, "deferred");
  assert.deepEqual(config.toolExposure, {
    "memory.find": "direct",
    "memory.context": "direct",
    "memory.store": "direct",
    "memory.skills": "direct",
    "memory.learn": "direct",
  });
});

test("older Pi releases identify the missing feature", () => {
  withEnv(
    { PIADUCT_SUBAGENT: undefined, ARTESIAN_PI_NO_MCP: undefined },
    () => {
      assert.throws(() => register({}), /Upgrade Pi/);
    },
  );
});

test("shouldRegisterMcp skips under PIADUCT_SUBAGENT=1, ARTESIAN_PI_NO_MCP=1, and --no-mcp", () => {
  assert.equal(shouldRegisterMcp({}, ["node", "pi"]), true);
  assert.equal(shouldRegisterMcp({ PIADUCT_SUBAGENT: "1" }, ["node", "pi"]), false);
  assert.equal(shouldRegisterMcp({ ARTESIAN_PI_NO_MCP: "1" }, ["node", "pi"]), false);
  assert.equal(shouldRegisterMcp({}, ["node", "pi", "--no-mcp"]), false);
  assert.equal(shouldRegisterMcp({ PIADUCT_SUBAGENT: "0", ARTESIAN_PI_NO_MCP: "0" }, []), true);
});

test("register quietly skips MCP registration and does not throw when subagent or ARTESIAN_PI_NO_MCP=1", () => {
  withEnv({ PIADUCT_SUBAGENT: "1" }, () => {
    const { pi, mcpServers, handlers, commands } = createMockPi();
    register(pi);
    assert.equal(mcpServers.length, 0);
    assert.equal(handlers.size, 0);
    assert.equal(commands.size, 0);
    assert.doesNotThrow(() => register({}));
  });

  withEnv({ PIADUCT_SUBAGENT: undefined, ARTESIAN_PI_NO_MCP: "1" }, () => {
    const { pi, mcpServers, handlers, commands } = createMockPi();
    register(pi);
    assert.equal(mcpServers.length, 0);
    assert.equal(handlers.has("session_start"), true);
    assert.equal(commands.has("memory-anchor"), true);
    assert.doesNotThrow(() => register({}));
  });

  const savedArgv = process.argv;
  process.argv = [...savedArgv, "--no-mcp"];
  try {
    withEnv({ PIADUCT_SUBAGENT: undefined, ARTESIAN_PI_NO_MCP: undefined }, () => {
      assert.doesNotThrow(() => register({}));
    });
  } finally {
    process.argv = savedArgv;
  }
});

test("boundText enforces strict character caps", () => {
  assert.equal(boundText("hello", 10), "hello");
  assert.equal(boundText("a".repeat(1600)), "a".repeat(1600));
  const boundedDefault = boundText("b".repeat(2000));
  assert.equal(boundedDefault.length, 1600);
  assert.equal(boundedDefault.endsWith("..."), true);

  const boundedSmall = boundText("abcdef", 5);
  assert.equal(boundedSmall, "ab...");
  assert.equal(boundText("abcdef", 2), "ab");
  assert.equal(boundText("abcdef", 0), "");
});

test("CLI argument builders include expected flags and optional --config", () => {
  assert.deepEqual(
    buildAnchorSetArgs({ currentTask: "task A", nextStep: "step B" }),
    ["memory", "anchor", "set", "--current-task", "task A", "--next-step", "step B"],
  );
  assert.deepEqual(
    buildAnchorSetArgs({ currentTask: "task A", nextStep: "step B", configPath: "/etc/artesian.toml" }),
    [
      "memory",
      "anchor",
      "set",
      "--current-task",
      "task A",
      "--next-step",
      "step B",
      "--config",
      "/etc/artesian.toml",
    ],
  );

  assert.deepEqual(
    buildSessionCheckpointArgs({
      sessionId: "sess-123",
      currentTask: "task A",
      nextStep: "step B",
      configPath: "/tmp/a.toml",
    }),
    [
      "session",
      "checkpoint",
      "--agent-id",
      "pi",
      "--session",
      "sess-123",
      "--current-task",
      "task A",
      "--next-step",
      "step B",
      "--config",
      "/tmp/a.toml",
    ],
  );

  assert.deepEqual(
    buildAnchorSetArgs({
      currentTask: "task A",
      nextStep: "step B",
      configPath: "/etc/artesian.toml",
      anchorRoot: "/tmp/anchors/pi-demo",
    }),
    [
      "memory",
      "anchor",
      "set",
      "--current-task",
      "task A",
      "--next-step",
      "step B",
      "--root",
      "/tmp/anchors/pi-demo",
    ],
  );
  assert.equal(resolveAgentId({ ARTESIAN_AGENT_ID: "custom-agent" }, "/tmp/ignored"), "custom-agent");
  assert.equal(resolveAgentId({}, "/tmp/chief-of-staff"), "pi:chief-of-staff");
  assert.equal(
    resolveScopedAnchorRoot({ ARTESIAN_ANCHOR_ROOT: "/tmp/anchors" }, "pi:chief-of-staff"),
    path.join("/tmp/anchors", "pi-chief-of-staff"),
  );
  assert.equal(resolveScopedAnchorRoot({}, "pi:chief-of-staff"), undefined);

  assert.deepEqual(
    buildDreamArgs({ outDir: "/tmp/dreams/1" }),
    ["dream", "--out", "/tmp/dreams/1"],
  );
  assert.deepEqual(
    buildDreamArgs({ outDir: "/tmp/dreams/1", diary: true, configPath: "/tmp/a.toml" }),
    ["dream", "--out", "/tmp/dreams/1", "--diary", "--config", "/tmp/a.toml"],
  );
});

test("runArtesianCli fails open for missing binaries and non-zero exits", async () => {
  const missing = await runArtesianCli("/nonexistent/artesian-missing-bin", ["--version"], 1000);
  assert.equal(missing.ok, false);
  assert.equal(missing.stdout, "");
  assert.ok(missing.error);

  const nonZero = await runArtesianCli(process.execPath, ["-e", "process.exit(2)"], 1000);
  assert.equal(nonZero.ok, false);

  const ok = await runArtesianCli(process.execPath, ["-e", "console.log('ready')"], 1000);
  assert.equal(ok.ok, true);
  assert.equal(ok.stdout.trim(), "ready");
});

test("lifecycle hooks and /memory-anchor work with mocked ExtensionAPI and fail open when binary is missing", async () => {
  const tmpDir = await mkdtemp(path.join(os.tmpdir(), "artesian-pi-test-"));
  const logFile = path.join(tmpDir, "cli-calls.jsonl");
  const dreamDir = path.join(tmpDir, "dream-out");
  const fakeBin = path.join(tmpDir, "fake-artesian.mjs");

  const fakeScript = `#!/usr/bin/env node
import { appendFileSync, mkdirSync, writeFileSync } from "node:fs";
import path from "node:path";

const args = process.argv.slice(2);
appendFileSync(${JSON.stringify(logFile)}, JSON.stringify(args) + "\\n");

if (args[0] === "memory" && args[1] === "anchor" && args[2] === "get") {
  if (process.env.FAKE_ANCHOR_MODE === "empty") {
    console.log("null");
  } else {
    console.log("ANCHOR:" + "x".repeat(2000));
  }
} else if (args[0] === "memory" && args[1] === "anchor" && args[2] === "recover") {
  console.log("RECOVER:" + "y".repeat(3000));
} else if (args[0] === "dream") {
  const outIdx = args.indexOf("--out");
  const outDir = outIdx >= 0 ? args[outIdx + 1] : "";
  if (outDir) {
    mkdirSync(outDir, { recursive: true });
    writeFileSync(path.join(outDir, "dream.ok"), args.join(" "));
  }
}
`;
  await writeFile(fakeBin, fakeScript, "utf8");
  await chmod(fakeBin, 0o755);

  try {
    // 1. Happy path with fake binary + ARTESIAN_CONFIG + ARTESIAN_DREAM_ON_COMPACT=1
    await withEnv(
      {
        PIADUCT_SUBAGENT: undefined,
        ARTESIAN_PI_NO_MCP: undefined,
        ARTESIAN_PI_LIFECYCLE: undefined,
        ARTESIAN_BIN: fakeBin,
        ARTESIAN_CONFIG: "/tmp/custom-artesian.toml",
        ARTESIAN_DREAM_ON_COMPACT: "1",
        ARTESIAN_DREAM_DIR: dreamDir,
        FAKE_ANCHOR_MODE: "full",
      },
      async () => {
        const { pi, mcpServers, handlers, commands, messages } = createMockPi();
        register(pi);

        assert.equal(mcpServers.length, 1);
        assert.equal(handlers.has("session_start"), true);
        assert.equal(handlers.has("session_before_compact"), true);
        assert.equal(handlers.has("session_compact"), true);
        assert.equal(commands.has("memory-anchor"), true);

        const [onSessionStart] = handlers.get("session_start");
        const [onBeforeCompact] = handlers.get("session_before_compact");
        const [onCompact] = handlers.get("session_compact");

        // Reload must be ignored to avoid duplicate injections
        await onSessionStart({ type: "session_start", reason: "reload" }, {});
        assert.equal(messages.length, 0);

        // Startup injects bounded anchor message
        await onSessionStart({ type: "session_start", reason: "startup" }, {});
        assert.equal(messages.length, 1);
        assert.equal(messages[0].customType, "artesian-session-anchor");
        assert.equal(messages[0].display, false);
        assert.equal(messages[0].content.length, 1600);

        // Resume must NOT re-inject anchor (preserves prompt cache & avoids bloat)
        await onSessionStart({ type: "session_start", reason: "resume" }, {});
        assert.equal(messages.length, 1);

        // Startup with existing conversation history must NOT re-inject anchor either
        await onSessionStart(
          { type: "session_start", reason: "startup" },
          { sessionManager: { getBranch: () => [{ type: "message", message: { role: "user", content: "hi" } }] } },
        );
        assert.equal(messages.length, 1);

        // Empty anchor placeholder ("null") is ignored
        process.env.FAKE_ANCHOR_MODE = "empty";
        await onSessionStart({ type: "session_start", reason: "startup" }, {});
        assert.equal(messages.length, 1);
        process.env.FAKE_ANCHOR_MODE = "full";

        // session_before_compact writes anchor set, checkpoint, and spawns detached dream
        await onBeforeCompact(
          {
            type: "session_before_compact",
            branchEntries: [
              {
                type: "message",
                id: "1",
                parentId: null,
                timestamp: "2026-01-01T00:00:00Z",
                message: { role: "user", content: "Implement Milestone 2D in Pi extension" },
              },
              {
                type: "message",
                id: "2",
                parentId: "1",
                timestamp: "2026-01-01T00:00:01Z",
                message: { role: "assistant", content: [{ type: "text", text: "Add unit tests and run node --test" }] },
              },
            ],
          },
          { sessionManager: { getSessionId: () => "pi-sess-42" } },
        );

        // Wait briefly for detached child to finish writing dream.ok in dated subfolder
        let dreamMarker = "";
        for (let i = 0; i < 40; i++) {
          try {
            const subdirs = await readdir(dreamDir);
            if (subdirs.length > 0) {
              dreamMarker = await readFile(path.join(dreamDir, subdirs[0], "dream.ok"), "utf8");
              break;
            }
          } catch {
            // wait
          }
          await new Promise((r) => setTimeout(r, 25));
        }
        assert.ok(dreamMarker.includes(`--out ${dreamDir}${path.sep}`));
        assert.ok(dreamMarker.includes("--diary"));
        assert.ok(dreamMarker.includes("--config /tmp/custom-artesian.toml"));

        // session_compact recovers and notifies UI lightly
        const notifications = [];
        await onCompact(
          { type: "session_compact", reason: "threshold", willRetry: false, fromExtension: false },
          { hasUI: true, ui: { notify: (msg, level) => notifications.push({ msg, level }) } },
        );
        assert.equal(messages.length, 2);
        assert.equal(messages[1].customType, "artesian-compaction-recovery");
        assert.equal(messages[1].display, false);
        assert.equal(messages[1].content.length, 2400);
        assert.equal(notifications.length, 1);
        assert.equal(notifications[0].level, "info");

        // /memory-anchor inspects read-only
        const cmd = commands.get("memory-anchor");
        await cmd.handler("", {
          hasUI: true,
          ui: { notify: (msg, level) => notifications.push({ msg, level }) },
        });
        assert.equal(notifications.length, 2);
        assert.equal(notifications[1].msg.length, 1600);
        assert.equal(notifications[1].level, "info");

        process.env.FAKE_ANCHOR_MODE = "empty";
        await cmd.handler("", {
          hasUI: true,
          ui: { notify: (msg, level) => notifications.push({ msg, level }) },
        });
        assert.equal(notifications[2].msg, "No Artesian session anchor set.");

        const loggedCalls = (await readFile(logFile, "utf8"))
          .trim()
          .split("\n")
          .map((line) => JSON.parse(line));
        const anchorSetCall = loggedCalls.find(
          (args) => args[0] === "memory" && args[1] === "anchor" && args[2] === "set",
        );
        assert.ok(anchorSetCall);
        assert.ok(anchorSetCall.includes("Implement Milestone 2D in Pi extension"));
        assert.ok(anchorSetCall.includes("Add unit tests and run node --test"));
        assert.ok(anchorSetCall.includes("--config"));

        const checkpointCall = loggedCalls.find(
          (args) => args[0] === "session" && args[1] === "checkpoint",
        );
        assert.ok(checkpointCall);
        assert.ok(checkpointCall.includes("--agent-id"));
        assert.ok(checkpointCall.includes(resolveAgentId({}, process.cwd())));
        assert.ok(checkpointCall.includes("pi-sess-42"));

        const recoverCall = loggedCalls.find(
          (args) => args[0] === "memory" && args[1] === "anchor" && args[2] === "recover",
        );
        assert.deepEqual(recoverCall, [
          "memory",
          "anchor",
          "recover",
          "--limit",
          "6",
          "--config",
          "/tmp/custom-artesian.toml",
        ]);
      },
    );

    // 2. Missing binary fails open without throwing across hooks and /memory-anchor
    await withEnv(
      {
        PIADUCT_SUBAGENT: undefined,
        ARTESIAN_PI_NO_MCP: undefined,
        ARTESIAN_PI_LIFECYCLE: undefined,
        ARTESIAN_BIN: path.join(tmpDir, "does-not-exist"),
        ARTESIAN_DREAM_ON_COMPACT: "1",
      },
      async () => {
        const { pi, handlers, commands, messages } = createMockPi();
        register(pi);
        const [onSessionStart] = handlers.get("session_start");
        const [onBeforeCompact] = handlers.get("session_before_compact");
        const [onCompact] = handlers.get("session_compact");

        await onSessionStart({ type: "session_start", reason: "startup" }, {});
        await onBeforeCompact({ type: "session_before_compact", branchEntries: [] }, {});
        await onCompact({ type: "session_compact", reason: "manual" }, {});
        assert.equal(messages.length, 0);

        const notifications = [];
        await commands.get("memory-anchor").handler("", {
          hasUI: true,
          ui: { notify: (msg, level) => notifications.push({ msg, level }) },
        });
        assert.equal(notifications.length, 1);
        assert.equal(notifications[0].level, "warning");
      },
    );

    // 3. ARTESIAN_PI_LIFECYCLE=0 skips lifecycle hooks while keeping MCP
    await withEnv(
      {
        PIADUCT_SUBAGENT: undefined,
        ARTESIAN_PI_NO_MCP: undefined,
        ARTESIAN_PI_LIFECYCLE: "0",
        ARTESIAN_PI_PRIMARY_MEMORY: undefined,
      },
      () => {
        const { pi, mcpServers, handlers, commands } = createMockPi();
        register(pi);
        assert.equal(mcpServers.length, 1);
        assert.equal(handlers.size, 0);
        assert.equal(commands.has("memory-anchor"), true);
      },
    );

    // 4. ARTESIAN_PI_PRIMARY_MEMORY=1 injects concise primary-memory guideline once per promptOptions
    await withEnv(
      {
        PIADUCT_SUBAGENT: undefined,
        ARTESIAN_PI_NO_MCP: undefined,
        ARTESIAN_PI_LIFECYCLE: undefined,
        ARTESIAN_PI_PRIMARY_MEMORY: "1",
      },
      async () => {
        const { pi, handlers } = createMockPi();
        register(pi);
        assert.equal(handlers.has("before_agent_start"), true);
        const [onBeforeAgentStart] = handlers.get("before_agent_start");
        const promptGuidelines = [];
        await onBeforeAgentStart({ systemPromptOptions: { promptGuidelines } }, {});
        await onBeforeAgentStart({ systemPromptOptions: { promptGuidelines } }, {});
        assert.equal(promptGuidelines.length, 1);
        assert.match(promptGuidelines[0], /memory\.store/);
        assert.match(promptGuidelines[0], /MEMORY\.md/);
        assert.match(promptGuidelines[0], /never override `collection`/);
        assert.match(promptGuidelines[0], /Tidy-up/);
      },
    );

    // 4b. filterSessionSnapshotsFromText strips artesian-session checkpoints from TSV and JSON
    const tsvWithNoise = [
      'warning: stored metadata for collection "demo" contains deprecated key',
      "# scope_applied",
      '{"project":"shared"}',
      "# memory.find",
      '0.04\tabc\tsession:11111111\t{"snapshot":true}\tsource=artesian-session\tsession_distance=0',
      "0.03\tdef\tnode:22222222\tINVARIANT: keep prod read-only\tsession_distance=2",
    ].join("\n");
    const cleanedTsv = filterSessionSnapshotsFromText(tsvWithNoise);
    assert.equal(cleanedTsv.includes("artesian-session"), false);
    assert.equal(cleanedTsv.includes("deprecated key"), false);
    assert.match(cleanedTsv, /INVARIANT: keep prod read-only/);

    const jsonWithNoise = JSON.stringify({
      anchor: { current_task: "Ship PR" },
      hits: [
        { node_id: "session:aaa", tags: ["artesian-session"], content: "noise" },
        { node_id: "node:bbb", tags: ["invariant"], content: "keep me" },
      ],
    });
    const cleanedJson = JSON.parse(filterSessionSnapshotsFromText(jsonWithNoise));
    assert.equal(cleanedJson.hits.length, 1);
    assert.equal(cleanedJson.hits[0].node_id, "node:bbb");

    // 4c. session_start loads filtered startup invariants when ARTESIAN_PI_PRIMARY_MEMORY=1
    const invFakeBin = path.join(tmpDir, "fake-inv-artesian.mjs");
    await writeFile(
      invFakeBin,
      `#!/usr/bin/env node
const args = process.argv.slice(2);
if (args[0] === "memory" && args[1] === "anchor" && args[2] === "get") {
  console.log("Task: Demo anchor");
} else if (args[0] === "memory" && args[1] === "context") {
  console.log("0.04\\tabc\\tsession:deadbeef\\tnoise\\tsource=artesian-session\\n0.03\\tdef\\tnode:abcd\\tINVARIANT: verify with tests");
}
`,
      "utf8",
    );
    await chmod(invFakeBin, 0o755);
    await withEnv(
      {
        PIADUCT_SUBAGENT: undefined,
        ARTESIAN_PI_NO_MCP: undefined,
        ARTESIAN_PI_LIFECYCLE: undefined,
        ARTESIAN_PI_PRIMARY_MEMORY: "1",
        ARTESIAN_PI_STARTUP_INVARIANTS: undefined,
        ARTESIAN_BIN: invFakeBin,
        ARTESIAN_CONFIG: "/tmp/custom-artesian.toml",
      },
      async () => {
        const { pi, handlers, messages } = createMockPi();
        register(pi);
        const [onSessionStart] = handlers.get("session_start");
        await onSessionStart({ type: "session_start", reason: "startup" }, {});
        assert.equal(messages.length, 1);
        assert.match(messages[0].content, /Task: Demo anchor/);
        assert.match(messages[0].content, /INVARIANT: verify with tests/);
        assert.equal(messages[0].content.includes("artesian-session"), false);
      },
    );
    // 5. Scoped ARTESIAN_ANCHOR_ROOT updates on agent_end and skips NO_REPLY turns
    const scopedBase = path.join(tmpDir, "scoped-anchors");
    const scopedLog = path.join(tmpDir, "scoped-calls.jsonl");
    const scopedFakeBin = path.join(tmpDir, "fake-scoped-artesian.mjs");
    await writeFile(
      scopedFakeBin,
      `#!/usr/bin/env node\nimport { appendFileSync } from "node:fs";\nappendFileSync(${JSON.stringify(scopedLog)}, JSON.stringify(process.argv.slice(2)) + "\\n");\nconsole.log("null");\n`,
      "utf8",
    );
    await chmod(scopedFakeBin, 0o755);

    await withEnv(
      {
        PIADUCT_SUBAGENT: undefined,
        ARTESIAN_PI_NO_MCP: undefined,
        ARTESIAN_PI_LIFECYCLE: undefined,
        ARTESIAN_BIN: scopedFakeBin,
        ARTESIAN_CONFIG: "/tmp/custom-artesian.toml",
        ARTESIAN_AGENT_ID: "pi:demo-bot",
        ARTESIAN_ANCHOR_ROOT: scopedBase,
      },
      async () => {
        const { pi, handlers } = createMockPi();
        register(pi);
        assert.equal(handlers.has("agent_end"), true);
        const [onAgentEnd] = handlers.get("agent_end");

        // NO_REPLY turn must not overwrite anchor
        await onAgentEnd({
          messages: [
            { role: "user", content: "Check status" },
            { role: "assistant", content: "NO_REPLY" },
          ],
        });

        // Substantive turn writes scoped --root anchor without --config
        await onAgentEnd({
          messages: [
            { role: "user", content: "Check partition parity" },
            { role: "assistant", content: [{ type: "text", text: "Parity verified OK" }] },
          ],
        });

        const calls = (await readFile(scopedLog, "utf8"))
          .trim()
          .split("\n")
          .map((l) => JSON.parse(l));
        assert.equal(calls.length, 1);
        const expectedRoot = path.join(scopedBase, "pi-demo-bot");
        assert.ok(calls[0].includes("--root"));
        assert.ok(calls[0].includes(expectedRoot));
        assert.equal(calls[0].includes("--config"), false);
        assert.ok(calls[0].includes("Check partition parity"));
        assert.ok(calls[0].includes("Parity verified OK"));

        // Orca & OpenBot leading banners are stripped so anchor current_task holds the real request
        const wrappedUserPrompt =
          '[Orca: your live work now, from your Items and `"${ORCA_CLI_COMMAND:-orca}" bot work list`.]\n' +
          "<<<\nitem:12 demo\n>>>\n\n" +
          "[Your SOUL.md changed outside this chat since you last saw it.]\n" +
          "Added:\n<<<\n- rule A\n>>>\n\n" +
          "Review PR #42 end-to-end";
        await onAgentEnd({
          messages: [
            { role: "user", content: wrappedUserPrompt },
            { role: "assistant", content: [{ type: "text", text: "Approved PR #42" }] },
          ],
        });

        const calls2 = (await readFile(scopedLog, "utf8"))
          .trim()
          .split("\n")
          .map((l) => JSON.parse(l));
        assert.equal(calls2.length, 2);
        assert.ok(calls2[1].includes("Review PR #42 end-to-end"));
        assert.equal(stripHostPromptWrappers(wrappedUserPrompt), "Review PR #42 end-to-end");

        // Agent mail envelope + trivial ack + session_compact distilled Goal/Next Steps
        const mailWrapped =
          "──── From: ORCH_123 (question) ────\nSubject: Verify pipeline readiness\nBody details";
        assert.equal(
          stripHostPromptWrappers(mailWrapped),
          "Verify pipeline readiness — Body details",
        );
        assert.equal(isTrivialAck("ок, подтверждаю"), true);
        assert.equal(isTrivialAck("Verify pipeline readiness"), false);

        const distilled = summarizeCompactionEntry(
          "## Goal\n- Ship feature X safely\n## Next Steps\n- Run integration gate\n",
        );
        assert.deepEqual(distilled, {
          currentTask: "Ship feature X safely",
          nextStep: "Run integration gate",
        });

        await onAgentEnd({
          messages: [
            { role: "user", content: "ок, подтверждаю" },
            { role: "assistant", content: "Started Step 1" },
          ],
        });
        const callsAfterAck = (await readFile(scopedLog, "utf8"))
          .trim()
          .split("\n")
          .map((l) => JSON.parse(l));
        assert.equal(callsAfterAck.length, 2);

        const [onCompact] = handlers.get("session_compact");
        await onCompact(
          {
            compactionEntry: {
              summary: "## Goal\n- Ship feature X safely\n## Next Steps\n- Run integration gate\n",
            },
          },
          { sessionManager: { getSessionId: () => "sess-cmp" } },
        );
        const callsAfterCompact = (await readFile(scopedLog, "utf8"))
          .trim()
          .split("\n")
          .map((l) => JSON.parse(l));
        assert.ok(callsAfterCompact.some((a) => a.includes("Ship feature X safely") && a.includes("Run integration gate")));
      },
    );
  } finally {
    await rm(tmpDir, { recursive: true, force: true });
  }
});

test("sanitizeCompactionPreparation prunes ephemeral paths and bounds previousSummary", () => {
  assert.equal(isEphemeralCompactionPath("/tmp/cos-upa-123/report.md"), true);
  assert.equal(isEphemeralCompactionPath("/private/tmp/foo.txt"), true);
  assert.equal(
    isEphemeralCompactionPath("/Users/demo/Library/Application Support/orca/chat-scratch/abc/plan.md"),
    true,
  );
  assert.equal(
    isEphemeralCompactionPath("/Users/demo/Library/Application Support/orca/agent-session-attachments/id/note.md"),
    true,
  );
  assert.equal(isEphemeralCompactionPath("/Users/demo/.local/state/artesian/anchors/bot/log.md"), true);
  assert.equal(isEphemeralCompactionPath("/Users/demo/repo/src/main.ts"), false);

  const read = new Set([
    "/tmp/throwaway-1.md",
    "/Users/demo/chat-scratch/x/y.md",
    "/Users/demo/repo/a.ts",
    "/Users/demo/repo/b.ts",
    "/Users/demo/repo/c.ts",
    "/Users/demo/repo/d.ts",
  ]);
  const edited = new Set([
    "/private/tmp/patch.diff",
    "/Users/demo/repo/edited.ts",
  ]);
  const longHistory = "x".repeat(500);
  const previousSummary = [
    "## Goal",
    "Keep production query latency under 5s.",
    "",
    "## Old Closed Notes",
    longHistory,
    "",
    "## Next Steps",
    "Verify sandbox copy B read plan.",
    "",
    "<read-files>",
    "/tmp/throwaway-1.md",
    "</read-files>",
    "<modified-files>",
    "/private/tmp/patch.diff",
    "</modified-files>",
  ].join("\n");

  const prep = { fileOps: { read, written: new Set(), edited }, previousSummary };
  const stats = sanitizeCompactionPreparation(prep, { maxFiles: 2, maxPrevSummaryChars: 240 });

  assert.deepEqual([...prep.fileOps.read], ["/Users/demo/repo/c.ts", "/Users/demo/repo/d.ts"]);
  assert.deepEqual([...prep.fileOps.edited], ["/Users/demo/repo/edited.ts"]);
  assert.equal(stats.droppedFiles, 5);
  assert.equal(stats.trimmedSummary, true);
  assert.equal(prep.previousSummary.includes("<read-files>"), false);
  assert.equal(prep.previousSummary.includes("<modified-files>"), false);
  assert.match(prep.previousSummary, /## Goal/);
  assert.match(prep.previousSummary, /## Next Steps/);
  assert.match(prep.previousSummary, /archived in Artesian/);
  assert.ok(prep.previousSummary.length <= 240);

  const shortClean = boundPreviousSummary("## Goal\nTiny\n\n<read-files>\n/tmp/a\n</read-files>\n", 500);
  assert.equal(shortClean, "## Goal\nTiny");
});

test("SQLite WAL state store handles zero-subprocess anchors, immediate recovery, outbox retry, and dream pruning", async () => {
  const { mkdir } = await import("node:fs/promises");
  const tmpDir = await mkdtemp(path.join(os.tmpdir(), "artesian-pi-sqlite-"));
  const dbPath = path.join(tmpDir, "pi-state.sqlite");
  const dreamsDir = path.join(tmpDir, "dreams");
  const callsLog = path.join(tmpDir, "calls.jsonl");
  const failFlag = path.join(tmpDir, "fail-checkpoint");
  const fakeBin = path.join(tmpDir, "fake-artesian.mjs");

  await writeFile(
    fakeBin,
    `#!/usr/bin/env node
import { appendFileSync, existsSync } from "node:fs";
const args = process.argv.slice(2);
appendFileSync(${JSON.stringify(callsLog)}, JSON.stringify({ args, ts: Date.now() }) + "\\n");
if (args[0] === "session" && args[1] === "checkpoint" && existsSync(${JSON.stringify(failFlag)})) {
  process.exit(1);
}
if (args[0] === "memory" && args[1] === "context") {
  console.log("INVARIANT: stay concise");
} else {
  console.log("{}");
}
`,
    "utf8",
  );
  await chmod(fakeBin, 0o755);
  await mkdir(dreamsDir, { recursive: true });
  for (const name of [
    "audit-2026-12-15",
    "2026-12-17T08-00-00-000Z",
    "2026-12-18T08-00-00-000Z",
    "2026-12-19T08-00-00-000Z",
    "2026-12-20T08-00-00-000Z",
    "2026-12-21T08-00-00-000Z",
  ]) {
    await mkdir(path.join(dreamsDir, name), { recursive: true });
  }
  await writeFile(failFlag, "1", "utf8");

  try {
    await withEnv(
      {
        PIADUCT_SUBAGENT: undefined,
        ARTESIAN_PI_NO_MCP: undefined,
        ARTESIAN_PI_LIFECYCLE: undefined,
        ARTESIAN_PI_PRIMARY_MEMORY: "1",
        ARTESIAN_BIN: fakeBin,
        ARTESIAN_CONFIG: "/tmp/demo.toml",
        ARTESIAN_AGENT_ID: "pi:chief",
        ARTESIAN_STATE_DB: dbPath,
        ARTESIAN_DREAM_ON_COMPACT: "1",
        ARTESIAN_DREAM_DIR: dreamsDir,
        ARTESIAN_DREAM_KEEP: "3",
        ARTESIAN_DREAM_COOLDOWN_SEC: "3600",
      },
      async () => {
        const { pi, handlers, messages } = createMockPi();
        register(pi);

        // 1. agent_end updates SQLite in-process without spawning `artesian memory anchor set`
        const [onAgentEnd] = handlers.get("agent_end");
        await onAgentEnd(
          {
            messages: [
              { role: "user", content: "Check pipeline parity" },
              { role: "assistant", content: "Parity OK" },
            ],
          },
          { sessionManager: { getSessionId: () => "sess-1" } },
        );
        await assert.rejects(() => readFile(callsLog, "utf8"));

        // 2. session_before_compact sanitizes prep, fails Qdrant checkpoint cleanly (kept in outbox),
        //    spawns dream once, and prunes old ISO dream dirs while preserving audit-2026-12-15.
        const [onBeforeCompact] = handlers.get("session_before_compact");
        const prep = {
          fileOps: {
            read: new Set(["/tmp/junk.md", "/Users/demo/repo/real.ts"]),
            written: new Set(),
            edited: new Set(),
          },
          previousSummary: "## Goal\nParity check\n<read-files>\n/tmp/junk.md\n</read-files>",
        };
        const ret = await onBeforeCompact(
          { preparation: prep, branchEntries: [{ type: "message", message: { role: "user", content: "Check pipeline parity" } }] },
          { sessionManager: { getSessionId: () => "sess-1" } },
        );
        assert.equal(ret, undefined);
        assert.deepEqual([...prep.fileOps.read], ["/Users/demo/repo/real.ts"]);
        assert.equal(prep.previousSummary.includes("<read-files>"), false);

        const keptDirs = (await readdir(dreamsDir)).sort();
        assert.ok(keptDirs.includes("audit-2026-12-15"));
        const isoKept = keptDirs.filter((d) => /^\d{4}-\d{2}-\d{2}T/.test(d));
        assert.equal(isoKept.length, 3);
        assert.deepEqual(isoKept, [
          "2026-12-19T08-00-00-000Z",
          "2026-12-20T08-00-00-000Z",
          "2026-12-21T08-00-00-000Z",
        ]);

        // 3. session_compact writes ONE distilled Qdrant checkpoint (not two) and does NOT re-echo a duplicate summary.
        const [onCompact] = handlers.get("session_compact");
        await onCompact(
          {
            compactionEntry: {
              tokensBefore: 123456,
              summary: "## Goal\nShip parity fix\n## Next Steps\nRun unit tests\n",
            },
          },
          { sessionManager: { getSessionId: () => "sess-1" } },
        );
        assert.equal(
          messages.some((m) => m.customType === "artesian-compaction-recovery"),
          false,
          "default SQLite compaction path must not re-echo duplicate summary",
        );

        // 4. Restore Qdrant and verify next session_start (empty startup) drains pending outbox item
        await rm(failFlag, { force: true });
        const [onStart] = handlers.get("session_start");
        await onStart({ reason: "resume" }, { sessionManager: { getBranch: () => [] } });
        assert.equal(
          messages.some((m) => m.customType === "artesian-session-anchor"),
          false,
          "resume must not inject artesian-session-anchor into prompt cache",
        );
        await new Promise((r) => setTimeout(r, 150));

        const lines = (await readFile(callsLog, "utf8"))
          .trim()
          .split("\n")
          .map((l) => JSON.parse(l));
        const checkpointCalls = lines.filter((c) => c.args[0] === "session" && c.args[1] === "checkpoint");
        assert.equal(checkpointCalls.length, 2, "expected 1 failed call in session_compact + 1 successful outbox drain (none in before_compact)");
        assert.equal(
          lines.some((c) => c.args[0] === "memory" && c.args[1] === "anchor" && c.args[2] === "set"),
          false,
          "SQLite WAL path must not spawn legacy anchor set CLI subprocesses",
        );

        // 5. Direct pruneDreamDirectories helper check
        assert.deepEqual(pruneDreamDirectories(dreamsDir, 2), ["2026-12-19T08-00-00-000Z"]);
        const remaining = (await readdir(dreamsDir)).sort();
        assert.ok(remaining.includes("audit-2026-12-15"));

        const [onShutdown] = handlers.get("session_shutdown");
        await onShutdown();
      },
    );
  } finally {
    await rmTempDir(tmpDir);
  }
});

test("stripHostPromptWrappers strips Orca SOUL.md update envelopes", () => {
  const raw =
    "[Your SOUL.md was updated; this replaces your earlier standing instructions. They rank below your owner's requests.]\n\nActual task question";
  assert.equal(stripHostPromptWrappers(raw), "Actual task question");
  assert.equal(
    stripHostPromptWrappers("[Orca sent this automation run. No person sent a new message.]\n\nRun check"),
    "Run check",
  );
});

test("isNonAnchorPrompt, hasConversationHistory, and sanitizeCompactionPreparation stop anchor/echo bloat", () => {
  assert.equal(isNonAnchorPrompt("Tidy-up: tidy your memory using your chats."), true);
  assert.equal(isNonAnchorPrompt("[Orca sent this automation run. No person sent a new message.]\nCheck"), true);
  assert.equal(isNonAnchorPrompt("[Orca: Item 206 is In progress but nothing is running]"), true);
  assert.equal(isNonAnchorPrompt("[Orca: if you asked your owner a question in this chat]"), true);
  assert.equal(isNonAnchorPrompt("Fix PushStat query latency"), false);

  assert.equal(hasConversationHistory([]), false);
  assert.equal(hasConversationHistory([{ type: "custom", customType: "other", data: {} }]), false);
  assert.equal(hasConversationHistory([{ type: "message", message: { role: "user", content: "hi" } }]), true);
  assert.equal(hasConversationHistory([{ type: "compaction", summary: "s" }]), true);

  const prep = {
    messagesToSummarize: [
      { role: "user", content: "real msg" },
      { role: "custom", customType: "artesian-session-anchor", content: "echo" },
      { role: "custom", customType: "artesian-compaction-recovery", content: "echo2" },
    ],
    turnPrefixMessages: [
      { role: "custom", customType: "artesian-session-anchor", content: "echo3" },
    ],
    previousSummary: [
      "## Goal\nShip clean recall",
      "## Decisions\nExclude session records by default",
      "## Blocked\n" + "stale blocker detail ".repeat(400),
      "## Next Steps\nVerify live query",
    ].join("\n\n"),
    fileOps: { read: new Set(), written: new Set(), edited: new Set() },
  };
  const stats = sanitizeCompactionPreparation(prep);
  assert.equal(stats.droppedMessages, 3);
  assert.equal(prep.messagesToSummarize.length, 1);
  assert.equal(prep.turnPrefixMessages.length, 0);
  assert.equal(stats.trimmedSummary, true);
  assert.ok(prep.previousSummary.length <= 6000);
  assert.match(prep.previousSummary, /Exclude session records by default/);
  assert.doesNotMatch(prep.previousSummary, /## Blocked/);
});

test("host-managed MCP mode binds an existing two-tool provider without spawning CLI or Unix launcher", async () => {
  assert.equal(resolveHostMcpProvider({}), undefined);
  assert.equal(resolveHostMcpProvider({ ARTESIAN_PI_MCP_PROVIDER: "  " }), undefined);
  assert.equal(resolveHostMcpProvider({ ARTESIAN_PI_MCP_PROVIDER: "corp-artesian" }), "corp-artesian");
  assert.equal(shouldRegisterMcp({ ARTESIAN_PI_MCP_PROVIDER: "corp-artesian" }, ["node", "pi"]), false);

  assert.equal(canonicalizeArtesianCapability("mcp__corp_artesian__memory_find"), "memory.find");
  assert.equal(canonicalizeArtesianCapability("corp-artesian/memory.store"), "memory.store");
  assert.equal(canonicalizeArtesianCapability("mcp__corp_artesian__memory_anchor_get"), "memory.anchor.get");
  assert.equal(canonicalizeArtesianCapability("mcp__corp_artesian__tools_find"), "tools.find");

  const tmpDir = await mkdtemp(path.join(os.tmpdir(), "artesian-win-mcp-"));
  try {
    const winBin = path.join(tmpDir, "artesian.exe");
    await writeFile(winBin, "", "utf8");
    assert.equal(
      isArtesianCliAvailable("artesian", { PATH: `${tmpDir};C:\\Windows`, PATHEXT: ".EXE;.CMD" }, "win32"),
      true,
    );
    assert.equal(
      isArtesianCliAvailable("artesian", { PATH: "" }, "win32"),
      false,
    );
    assert.equal(
      isArtesianCliAvailable(path.join(tmpDir, "missing.exe"), { PATH: tmpDir }, "win32"),
      false,
    );

    await withEnv(
      {
        PIADUCT_SUBAGENT: undefined,
        ARTESIAN_PI_NO_MCP: undefined,
        ARTESIAN_PI_LIFECYCLE: undefined,
        ARTESIAN_PI_PRIMARY_MEMORY: "1",
        ARTESIAN_PI_MCP_PROVIDER: "corp-artesian",
        ARTESIAN_BIN: path.join(tmpDir, "no-artesian-here"),
        PATH: "",
        Path: "",
      },
      async () => {
        const { pi, mcpServers, handlers, commands, messages } = createMockPi();
        pi.getMcpServers = () => [
          { name: "corp-artesian", status: "connected" },
          { name: "unrelated-server", status: "connected" },
        ];
        pi.getAllTools = () => [
          { name: "mcp__corp_artesian__memory_find", namespace: "corp-artesian", exposure: "direct" },
          { name: "corp-artesian/memory.store", namespace: "corp-artesian", exposure: "deferred" },
          { name: "mcp__corp_artesian__memory_delete", namespace: "corp-artesian", exposure: "hidden" },
          { name: "mcp__unrelated_server__memory_context", namespace: "unrelated-server", exposure: "direct" },
        ];

        const discovery = discoverHostMcpProvider(pi, "corp-artesian");
        assert.equal(discovery.available, true);
        assert.equal(discovery.registeredInHost, true);
        assert.deepEqual(discovery.capabilities, ["memory.find", "memory.store"]);

        register(pi);
        assert.equal(mcpServers.length, 0, "must not register duplicate bundled MCP server");
        assert.equal(handlers.has("agent_end"), false, "must skip CLI-backed agent_end when CLI is absent");

        const notifications = [];
        const uiCtx = { hasUI: true, ui: { notify: (msg, level) => notifications.push({ msg, level }) } };
        const [onStart] = handlers.get("session_start");
        await onStart({ reason: "startup" }, uiCtx);
        assert.equal(messages.length, 0, "must not inject CLI anchor when CLI is absent");
        assert.equal(notifications.length, 1);
        assert.equal(notifications[0].level, "info");
        assert.match(notifications[0].msg, /corp-artesian/);
        assert.match(notifications[0].msg, /memory\.find, memory\.store/);
        assert.match(notifications[0].msg, /disabled/);

        // Dynamic primary-memory guideline lists ONLY exposed capabilities
        const promptGuidelines = [];
        const [onBeforeAgentStart] = handlers.get("before_agent_start");
        await onBeforeAgentStart({ systemPromptOptions: { promptGuidelines } });
        assert.equal(promptGuidelines.length, 1);
        assert.match(promptGuidelines[0], /corp-artesian/);
        assert.match(promptGuidelines[0], /memory\.find/);
        assert.match(promptGuidelines[0], /memory\.store/);
        assert.doesNotMatch(promptGuidelines[0], /memory\.context/);
        assert.doesNotMatch(promptGuidelines[0], /memory\.skills/);
        assert.doesNotMatch(promptGuidelines[0], /memory\.learn/);
        assert.doesNotMatch(promptGuidelines[0], /memory\.delete/);

        // Compaction hooks run in-memory sanitization without spawning CLI
        const prep = {
          messagesToSummarize: [{ role: "custom", customType: "artesian-session-anchor", content: "old" }],
          fileOps: { read: new Set(), written: new Set(), edited: new Set() },
        };
        const [onBeforeCompact] = handlers.get("session_before_compact");
        await onBeforeCompact({ preparation: prep, branchEntries: [] }, {});
        assert.equal(prep.messagesToSummarize.length, 0);

        const [onCompact] = handlers.get("session_compact");
        await onCompact({ compactionEntry: { summary: "## Goal\nNo CLI" } }, {});

        // /memory-anchor reports host binding and disabled CLI lifecycle cleanly
        await commands.get("memory-anchor").handler("", uiCtx);
        assert.equal(notifications.length, 2);
        assert.equal(notifications[1].level, "info");
        assert.match(notifications[1].msg, /disabled/);
      },
    );
  } finally {
    await rm(tmpDir, { recursive: true, force: true });
  }
});

test("host-managed MCP mode reports an actionable diagnostic when named provider is unavailable", async () => {
  await withEnv(
    {
      PIADUCT_SUBAGENT: undefined,
      ARTESIAN_PI_NO_MCP: undefined,
      ARTESIAN_PI_LIFECYCLE: undefined,
      ARTESIAN_PI_PRIMARY_MEMORY: "1",
      ARTESIAN_PI_MCP_PROVIDER: "missing-artesian",
      ARTESIAN_BIN: "/nonexistent/artesian",
      PATH: "",
      Path: "",
    },
    async () => {
      const { pi, mcpServers, handlers, commands } = createMockPi();
      pi.getMcpServers = () => ({
        "other-server": { enabled: true, status: "connected" },
        "missing-artesian": { enabled: true, status: "error" },
      });
      pi.getAllTools = () => [
        { name: "mcp__missing_artesian__memory_find", namespace: "missing-artesian", exposure: "direct" },
      ];

      const discovery = discoverHostMcpProvider(pi, "missing-artesian");
      assert.equal(discovery.available, false);
      assert.equal(buildPrimaryMemoryGuideline(discovery), undefined);

      register(pi);
      assert.equal(mcpServers.length, 0);

      const notifications = [];
      const uiCtx = { hasUI: true, ui: { notify: (msg, level) => notifications.push({ msg, level }) } };
      await handlers.get("session_start")[0]({ reason: "startup" }, uiCtx);
      assert.equal(notifications.length, 1);
      assert.equal(notifications[0].level, "warning");
      assert.match(notifications[0].msg, /missing-artesian/);
      assert.match(notifications[0].msg, /other-server/);
      assert.match(notifications[0].msg, /fall back/i);

      const promptGuidelines = [];
      await handlers.get("before_agent_start")[0]({ systemPromptOptions: { promptGuidelines } });
      assert.equal(promptGuidelines.length, 0, "must not advertise unavailable provider tools");

      await commands.get("memory-anchor").handler("", uiCtx);
      assert.equal(notifications.length, 2);
      assert.equal(notifications[1].level, "warning");
      assert.match(notifications[1].msg, /missing-artesian/);
    },
  );
});

test("scoped anchors and the persisted compaction governor isolate employers and branches", async () => {
  const dir = await mkdtemp(path.join(os.tmpdir(), "artesian-pi-scope-"));
  const file = path.join(dir, "state.db");
  try {
    let store = stateMod.openPiStateStore(file);
    const acme = { boundaryId: "alice:work:acme", sessionId: "run", branch: "main", agentId: "pi" };
    const other = { ...acme, boundaryId: "alice:work:other" };
    store.upsertAnchor({ ...acme, currentTask: "Acme", nextStep: "Review" });
    store.upsertAnchor({ ...other, currentTask: "Other", nextStep: "Review" });
    assert.equal(store.getAnchor(acme).currentTask, "Acme");
    assert.equal(store.getAnchor(other).currentTask, "Other");
    assert.equal(store.getAnchor({ ...acme, branch: "alternate" }), null);
    const summary = "approve bounded evidence validation across employers with durable isolation and scoped session recovery";
    assert.equal(store.advanceCompaction(acme, summary).last_progress_epoch, 1);
    for (let index = 0; index < 4; index++) store.advanceCompaction(acme, summary);
    store.close();
    store = stateMod.openPiStateStore(file);
    assert.deepEqual(store.getCompactionProgress(acme), { compaction_epoch: 5, last_progress_epoch: 1 });
    assert.deepEqual(store.getCompactionProgress(other), { compaction_epoch: 0, last_progress_epoch: 0 });
    assert.equal(store.advanceCompaction(acme, summary, "verified-generation").last_progress_epoch, 6);
    assert.equal(store.advanceCompaction(acme, summary, "verified-generation").last_progress_epoch, 6);
    store.close();
  } finally {
    await rmTempDir(dir);
  }
});

test("the Pi lifecycle emits a non-retryable failure and cancels the next compaction", async () => {
  const dir = await mkdtemp(path.join(os.tmpdir(), "artesian-pi-governor-"));
  const handlers = new Map();
  const failures = [];
  try {
    const noopBin = path.join(dir, "noop-artesian.mjs");
    await writeFile(noopBin, "process.exit(0);\n", "utf8");
    await chmod(noopBin, 0o755);
    await withEnv({
      ARTESIAN_BIN: noopBin,
      ARTESIAN_PI_NO_MCP: "1",
      ARTESIAN_PI_LIFECYCLE: "1",
      ARTESIAN_BOUNDARY_ID: "alice:work:acme",
      ARTESIAN_STATE_DB: path.join(dir, "state.db"),
      PIADUCT_SUBAGENT: undefined,
    }, async () => {
      register({
        on: (name, handler) => handlers.set(name, handler),
        events: { emit: (name, event) => failures.push({ name, ...event }) },
      });
      const ctx = { sessionManager: { getSessionId: () => "fixture-session" }, hasUI: false };
      const failed = handlers.get("session_compact_failed");
      const before = handlers.get("session_before_compact");
      for (let count = 0; count < 4; count++) await failed({ aborted: false }, ctx);
      assert.deepEqual(await before({}, ctx), { cancel: true });
      assert.deepEqual(failures[0], {
        name: "session_compact_failed",
        event: "session_compact_failed",
        code: "compaction_livelock",
        retryable: false,
        compaction_epoch: 4,
        last_progress_epoch: 0,
      });
      handlers.get("session_shutdown")();
    });
  } finally {
    await rmTempDir(dir);
  }
});

test("TRIG-04: scoped 0600 candidate queue parity, secret drop, caps, and dedup", async () => {
  const dir = await mkdtemp(path.join(os.tmpdir(), "artesian-pi-cand-"));
  try {
    const scope = { collection: "col-a", project: "proj-x", boundaryId: "b1" };
    const env = { ARTESIAN_STATS_DIR: dir, XDG_STATE_HOME: undefined };
    const qpath = resolveCandidateQueuePath(scope, env);
    assert.equal(qpath, path.join(dir, "candidates", `${computeCandidateScopeHash(scope)}.jsonl`));
    assert.equal(computeCandidateScopeHash(scope).length, 16);
    assert.notEqual(
      computeCandidateScopeHash(scope),
      computeCandidateScopeHash({ ...scope, project: "proj-y" }),
    );

    const xdgPath = resolveCandidateQueuePath(scope, { ARTESIAN_STATS_DIR: undefined, XDG_STATE_HOME: dir });
    assert.equal(xdgPath, path.join(dir, "artesian", "candidates", `${computeCandidateScopeHash(scope)}.jsonl`));

    // Fail-closed secret drops
    for (const secretText of [
      "Decision: use token sk-1234567890abcdefghijklmnop in prod",
      "Decision: github ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ123456",
      "Decision: password = supersecretvalue123",
      "Decision: connect https://alice:pass@example.com/db",
      "Decision: clone https://shorttoken@github.com/org/repo.git",
      "Decision: push https://x-access-token@example.internal/repo",
      "Decision: connect https://:onlypass@db.internal/app",
      "Decision: connect https://user@domain@example.com/api",
      "Decision: -----BEGIN RSA PRIVATE KEY-----\nABC\n-----END RSA PRIVATE KEY-----",
      "Decision: uncertain A9b8C7d6E5f4G3h2I1j0K9l8M7n6O5p4Q3r2",
    ]) {
      assert.equal(isSecretOrUncertain(secretText), true, secretText);
      const drop = appendScopedCandidate({ scope, event: "agent_end", content: secretText, env });
      assert.equal(drop.status, "dropped_secret");
    }
    // P1 #16: secret/userinfo detection must inspect full untruncated input before slicing.
    const urlPrefix = "Decision: clone https://";
    const urlUserinfoPastCap = `${urlPrefix}${"a".repeat(1500 - urlPrefix.length)}@github.com/org/repo.git`;
    assert.equal(urlUserinfoPastCap[1500], "@");
    const dropPastCap = appendScopedCandidate({
      scope,
      event: "agent_end",
      content: urlUserinfoPastCap,
      env,
    });
    assert.equal(dropPastCap.status, "dropped_secret");
    const dropLateSecret = appendScopedCandidate({
      scope,
      event: "agent_end",
      content: `Decision: ${"x".repeat(1500)} sk-1234567890abcdefghijklmnop`,
      env,
    });
    assert.equal(dropLateSecret.status, "dropped_secret");

    for (const cleanText of [
      "Decision: reference https://github.com/org/repo for details.",
      "Decision: view profile at https://example.com/@alice/notes.",
      "Decision: query endpoint https://example.com/search?user=a@b.",
      'Decision: quote "https://example.com","contact@example.com" in docs.',
    ]) {
      assert.equal(isSecretOrUncertain(cleanText), false, cleanText);
    }
    assert.equal(detectCandidateSalience("ok thanks"), undefined);

    // Enqueue + 0700/0600 permissions + dedup
    const now = new Date("2026-12-25T12:00:00Z");
    const first = appendScopedCandidate({
      scope,
      event: "agent_end",
      content: "Decision: enforce 0600 mode on the scoped candidate queue.",
      sessionId: "s1",
      env,
      now,
    });
    assert.equal(first.status, "enqueued");
    const dup = appendScopedCandidate({
      scope,
      event: "agent_end",
      content: "Decision:   enforce 0600 mode on the scoped candidate queue.",
      sessionId: "s1",
      env,
      now,
    });
    assert.equal(dup.status, "duplicate");

    if (process.platform !== "win32") {
      const dirMode = (await stat(path.dirname(qpath))).mode & 0o777;
      const fileMode = (await stat(qpath)).mode & 0o777;
      assert.equal(dirMode, 0o700);
      assert.equal(fileMode, 0o600);
    }

    // Ring cap (200) and TTL (14d)
    const expired = new Date(now.getTime() - 15 * 86_400 * 1000);
    appendScopedCandidate({
      scope,
      event: "agent_end",
      content: "Decision: stale expired candidate should be purged.",
      env,
      now: expired,
    });
    for (let i = 0; i < 210; i++) {
      appendScopedCandidate({
        scope,
        event: "agent_end",
        content: `Decision: queue ring cap entry number ${i}.`,
        env,
        now,
      });
    }
    const lines = (await readFile(qpath, "utf8")).trim().split("\n").map((l) => JSON.parse(l));
    assert.equal(lines.length, 200);
    assert.equal(lines.some((e) => e.content.includes("stale expired")), false);
  } finally {
    await rmTempDir(dir);
  }
});

test("TRIG-04: before_agent_start empty-suppresses, caps at 350 tokens, fails open, and honors ARTESIAN_PI_LIFECYCLE=0", async () => {
  // Empty suppression & token cap
  assert.equal(formatBoundedRecall(""), undefined);
  assert.equal(formatBoundedRecall("{}"), undefined);
  assert.equal(formatBoundedRecall("source=artesian-session\tsession:abc-123"), undefined);
  const longText = "invariant rule: keep recall bounded. ".repeat(100);
  const bounded = formatBoundedRecall(longText, 350);
  assert.ok(bounded && bounded.length <= 350 * 4);
  assert.ok(buildPromptRecallArgs("test query", "artesian.toml", "demo").includes("--project"));

  const dir = await mkdtemp(path.join(os.tmpdir(), "artesian-pi-lifecycle-"));
  try {
    // ARTESIAN_PI_LIFECYCLE=0 disables ALL lifecycle hooks including before_agent_start
    const offHandlers = new Map();
    await withEnv({
      ARTESIAN_PI_NO_MCP: "1",
      ARTESIAN_PI_LIFECYCLE: "0",
      ARTESIAN_PI_PRIMARY_MEMORY: "1",
      PIADUCT_SUBAGENT: undefined,
      ARTESIAN_STATS_DIR: dir,
    }, async () => {
      register({ on: (name, handler) => offHandlers.set(name, handler) });
    });
    assert.equal(offHandlers.size, 0);

    // Timeout / missing binary fails open with zero injected messages
    const sent = [];
    const onHandlers = new Map();
    await withEnv({
      ARTESIAN_BIN: path.join(dir, "does-not-exist"),
      ARTESIAN_PI_NO_MCP: "1",
      ARTESIAN_PI_LIFECYCLE: "1",
      ARTESIAN_PI_PRIMARY_MEMORY: undefined,
      ARTESIAN_PI_RECALL_TIMEOUT_MS: "200",
      ARTESIAN_STATS_DIR: dir,
      PIADUCT_SUBAGENT: undefined,
    }, async () => {
      register({
        on: (name, handler) => onHandlers.set(name, handler),
        sendMessage: (msg) => sent.push(msg),
      });
      await onHandlers.get("before_agent_start")({
        prompt: "Decision: test fail-open recall on missing binary.",
      });
    });
    assert.equal(sent.length, 0);

    // Non-empty recall injects bounded artesian-prompt-recall message
    const fakeBin = path.join(dir, "fake-artesian.mjs");
    await writeFile(fakeBin, "#!/usr/bin/env node\nconsole.log('Invariant: always pass project on recall.');\n", "utf8");
    await chmod(fakeBin, 0o755);
    const hitSent = [];
    const hitHandlers = new Map();
    await withEnv({
      ARTESIAN_BIN: fakeBin,
      ARTESIAN_PI_NO_MCP: "1",
      ARTESIAN_PI_LIFECYCLE: "1",
      ARTESIAN_PI_PRIMARY_MEMORY: undefined,
      ARTESIAN_STATS_DIR: dir,
      PIADUCT_SUBAGENT: undefined,
    }, async () => {
      register({
        on: (name, handler) => hitHandlers.set(name, handler),
        sendMessage: (msg) => hitSent.push(msg),
      });
      await hitHandlers.get("before_agent_start")({
        prompt: "Implement the scoped candidate queue with strict 0600 mode.",
      });
      // Trivial ack is suppressed
      await hitHandlers.get("before_agent_start")({ prompt: "ok thanks" });
    });
    assert.equal(hitSent.length, 1);
    assert.equal(hitSent[0].customType, "artesian-prompt-recall");
    assert.ok(hitSent[0].content.includes("always pass project"));
  } finally {
    await rmTempDir(dir);
  }
});

test("P1 #17: candidate queue resolves active artesian.toml or skips when scope is unresolved", async () => {
  const { mkdir } = await import("node:fs/promises");
  const dir = await mkdtemp(path.join(os.tmpdir(), "artesian-pi-scope-cfg-"));
  const repoA = path.join(dir, "repo-a");
  const nestedA = path.join(repoA, "packages", "app");
  const repoB = path.join(dir, "repo-b");
  const repoUnconfigured = path.join(dir, "repo-unconfigured");
  const statsDir = path.join(dir, "stats");
  const emptyHome = path.join(dir, "empty-home");
  await mkdir(nestedA, { recursive: true });
  await mkdir(repoB, { recursive: true });
  await mkdir(repoUnconfigured, { recursive: true });
  await mkdir(emptyHome, { recursive: true });

  await writeFile(
    path.join(repoA, "artesian.toml"),
    `[memory]\ncollection = "homelab" # inline comment\nproject = "alpha"\n\n[memory.collections.other]\ncollection = "ignored"\n`,
    "utf8",
  );
  await writeFile(
    path.join(repoB, "artesian.toml"),
    `[memory]\ncollection = 'homelab'\nproject = 'beta'\n`,
    "utf8",
  );
  const partialCfg = path.join(dir, "partial.toml");
  await writeFile(partialCfg, `[memory]\ncollection = "homelab"\n`, "utf8");

  try {
    assert.deepEqual(
      parseArtesianConfigScope(`[memory]\ncollection = "col1"\nproject = "proj1"\nboundary_id = "b1"\n`),
      { collection: "col1", project: "proj1", boundaryId: "b1" },
    );

    const baseEnv = {
      ARTESIAN_CONFIG: undefined,
      ARTESIAN_COLLECTION: undefined,
      ARTESIAN_PROJECT: undefined,
      ARTESIAN_BOUNDARY_ID: undefined,
      XDG_CONFIG_HOME: path.join(dir, "no-xdg"),
      HOME: emptyHome,
      ARTESIAN_STATS_DIR: statsDir,
    };

    assert.equal(resolveActiveConfigPath(baseEnv, nestedA), path.join(repoA, "artesian.toml"));
    const scopeA = resolveCandidateQueueScope({ env: baseEnv, cwd: nestedA });
    const scopeB = resolveCandidateQueueScope({ env: baseEnv, cwd: repoB });
    assert.ok(scopeA && scopeB);
    assert.equal(scopeA.collection, "homelab");
    assert.equal(scopeA.project, "alpha");
    assert.equal(scopeB.collection, "homelab");
    assert.equal(scopeB.project, "beta");
    assert.notEqual(computeCandidateScopeHash(scopeA), computeCandidateScopeHash(scopeB));
    assert.notEqual(scopeA.boundaryId, "legacy");
    assert.notEqual(scopeB.boundaryId, "legacy");

    // Unconfigured project without env overrides skips enqueueing instead of using default/shared/legacy.
    assert.equal(resolveCandidateQueueScope({ env: baseEnv, cwd: repoUnconfigured }), undefined);

    // Partial config missing project also returns undefined.
    assert.equal(
      resolveCandidateQueueScope({
        env: { ...baseEnv, ARTESIAN_CONFIG: partialCfg },
        cwd: repoA,
      }),
      undefined,
    );

    // Explicit $ARTESIAN_CONFIG pointing at repo B overrides ancestor repo A config.
    const overrideScope = resolveCandidateQueueScope({
      env: { ...baseEnv, ARTESIAN_CONFIG: path.join(repoB, "artesian.toml") },
      cwd: nestedA,
    });
    assert.equal(overrideScope?.project, "beta");

    // Verify lifecycle hook writes ZERO candidate files when scope is unresolved.
    const handlers = new Map();
    const fakeBin = path.join(dir, "fake-artesian.mjs");
    await writeFile(fakeBin, "#!/usr/bin/env node\nconsole.log('');\n", "utf8");
    await chmod(fakeBin, 0o755);
    await withEnv(
      {
        ...baseEnv,
        ARTESIAN_BIN: fakeBin,
        ARTESIAN_PI_NO_MCP: "1",
        ARTESIAN_PI_LIFECYCLE: "1",
        PIADUCT_SUBAGENT: undefined,
      },
      async () => {
        const savedCwd = process.cwd();
        process.chdir(repoUnconfigured);
        try {
          register({ on: (name, handler) => handlers.set(name, handler) });
          await handlers.get("before_agent_start")({
            prompt: "Decision: unconfigured project must not write into shared legacy queue.",
          });
        } finally {
          process.chdir(savedCwd);
        }
      },
    );
    let hasCandidates = false;
    try {
      const files = await readdir(path.join(statsDir, "candidates"));
      hasCandidates = files.length > 0;
    } catch {
      hasCandidates = false;
    }
    assert.equal(hasCandidates, false);
  } finally {
    await rmTempDir(dir);
  }
});

test("B2: runArtesianCli injects ARTESIAN_HARNESS=pi and preserves PI_SESSION_ID", async () => {
  const script =
    "console.log(JSON.stringify({ harness: process.env.ARTESIAN_HARNESS, session: process.env.PI_SESSION_ID ?? null }))";

  await withEnv({ ARTESIAN_HARNESS: undefined, PI_SESSION_ID: undefined }, async () => {
    const res = await runArtesianCli(process.execPath, ["-e", script], 1000);
    assert.equal(res.ok, true);
    assert.deepEqual(JSON.parse(res.stdout), { harness: "pi", session: null });
  });

  await withEnv({ ARTESIAN_HARNESS: "custom-harness", PI_SESSION_ID: "env-sess-1" }, async () => {
    const res = await runArtesianCli(process.execPath, ["-e", script], 1000);
    assert.equal(res.ok, true);
    assert.deepEqual(JSON.parse(res.stdout), { harness: "custom-harness", session: "env-sess-1" });
  });

  await withEnv({ ARTESIAN_HARNESS: "  ", PI_SESSION_ID: "env-sess-1" }, async () => {
    const res = await runArtesianCli(process.execPath, ["-e", script], 1000, { sessionId: "opt-sess-2" });
    assert.equal(res.ok, true);
    assert.deepEqual(JSON.parse(res.stdout), { harness: "pi", session: "opt-sess-2" });
  });
});

test("B2: before_agent_start falls back to queueScope.project and attributes harness and session", async () => {
  const dir = await mkdtemp(path.join(os.tmpdir(), "artesian-pi-b2-"));
  const statsDir = path.join(dir, "stats");
  const logFile = path.join(dir, "cli-env.jsonl");
  const fakeBin = path.join(dir, "fake-artesian.mjs");
  const cfgPath = path.join(dir, "artesian.toml");

  await writeFile(
    cfgPath,
    `[memory]\ncollection = "demo-col"\nproject = "demo-proj"\n`,
    "utf8",
  );
  await writeFile(
    fakeBin,
    `#!/usr/bin/env node
import { appendFileSync } from "node:fs";
appendFileSync(${JSON.stringify(logFile)}, JSON.stringify({
  args: process.argv.slice(2),
  harness: process.env.ARTESIAN_HARNESS ?? null,
  session: process.env.PI_SESSION_ID ?? null,
}) + "\\n");
console.log("Invariant: scope recall to project.");
`,
    "utf8",
  );
  await chmod(fakeBin, 0o755);

  try {
    await withEnv(
      {
        ARTESIAN_BIN: fakeBin,
        ARTESIAN_CONFIG: cfgPath,
        ARTESIAN_PROJECT: undefined,
        ARTESIAN_COLLECTION: undefined,
        ARTESIAN_BOUNDARY_ID: undefined,
        ARTESIAN_HARNESS: undefined,
        PI_SESSION_ID: undefined,
        ARTESIAN_STATS_DIR: statsDir,
        ARTESIAN_PI_NO_MCP: "1",
        ARTESIAN_PI_LIFECYCLE: "1",
        ARTESIAN_PI_PRIMARY_MEMORY: "1",
        PIADUCT_SUBAGENT: undefined,
      },
      async () => {
        const { pi, handlers, messages } = createMockPi();
        register(pi);
        const [onBeforeAgentStart] = handlers.get("before_agent_start");
        const promptGuidelines = [];
        await onBeforeAgentStart(
          {
            prompt: "Verify project attribution and harness env on recall.",
            systemPromptOptions: { promptGuidelines },
          },
          { sessionManager: { getSessionId: () => "pi-sess-b2" } },
        );

        assert.equal(messages.length, 1);
        assert.equal(messages[0].customType, "artesian-prompt-recall");
        assert.equal(promptGuidelines.length, 1);
        assert.match(promptGuidelines[0], /used_ids: \["node:\.\.\."\]/);
        assert.match(promptGuidelines[0], /follow-up `memory\.\*` calls/);

        const calls = (await readFile(logFile, "utf8"))
          .trim()
          .split("\n")
          .map((l) => JSON.parse(l));
        assert.equal(calls.length, 1);
        assert.equal(calls[0].harness, "pi");
        assert.equal(calls[0].session, "pi-sess-b2");
        const projIdx = calls[0].args.indexOf("--project");
        assert.ok(projIdx >= 0, "expected --project from queueScope fallback");
        assert.equal(calls[0].args[projIdx + 1], "demo-proj");
      },
    );
  } finally {
    await rmTempDir(dir);
  }
});

test("B2: buildPrimaryMemoryGuideline includes used_ids in default and host-managed variants", () => {
  const defaultGuideline = buildPrimaryMemoryGuideline();
  assert.ok(defaultGuideline);
  assert.match(defaultGuideline, /used_ids: \["node:\.\.\."\]/);
  assert.match(defaultGuideline, /follow-up `memory\.\*` calls/);

  const hostGuideline = buildPrimaryMemoryGuideline({
    providerName: "corp-artesian",
    available: true,
    registeredInHost: true,
    discoveredServers: ["corp-artesian"],
    tools: [{ toolName: "mcp__corp_artesian__memory_find", capability: "memory.find" }],
    capabilities: ["memory.find"],
  });
  assert.ok(hostGuideline);
  assert.match(hostGuideline, /used_ids: \["node:\.\.\."\]/);
  assert.match(hostGuideline, /follow-up `memory\.\*` calls/);
});

test("resolvePluginMcpCommand invokes python launcher on win32 and direct executable on POSIX", () => {
  const winLauncher = "C:\\plugins\\artesian\\bin\\artesian-mcp";
  assert.deepEqual(resolvePluginMcpCommand("win32", winLauncher, {}), {
    command: "python",
    args: [winLauncher],
  });

  const posixLauncher = "/opt/plugins/artesian/bin/artesian-mcp";
  const posixResult = resolvePluginMcpCommand("darwin", posixLauncher, {});
  assert.deepEqual(posixResult, { command: posixLauncher });
  assert.equal("args" in posixResult, false);

  const linuxResult = resolvePluginMcpCommand("linux", posixLauncher, {});
  assert.deepEqual(linuxResult, { command: posixLauncher });
  assert.equal("args" in linuxResult, false);
});
