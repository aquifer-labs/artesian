// SPDX-License-Identifier: Apache-2.0
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { fileURLToPath } from "node:url";

const root = new URL("../../../", import.meta.url);
const manifest = JSON.parse(await readFile(new URL("package.json", root), "utf8"));
const [extension] = manifest.pi.extensions;
const { default: register } = await import(new URL(extension, root));

test("the Pi package registers the common launcher and its two memory tools", () => {
  const registrations = [];
  register({ registerMcpServer: (name, config) => registrations.push({ name, config }) });
  assert.equal(registrations.length, 1);
  const [{ name, config }] = registrations;
  assert.equal(name, "artesian-memory");
  assert.equal(config.command, fileURLToPath(new URL("plugins/artesian/bin/artesian-mcp", root)));
  assert.equal(config.exposure, "hidden");
  assert.deepEqual(config.toolExposure, { "memory.find": "direct", "memory.store": "direct" });
});

test("older Pi releases identify the missing feature", () => {
  assert.throws(() => register({}), /Upgrade Pi/);
});
