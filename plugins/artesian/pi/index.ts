// SPDX-License-Identifier: Apache-2.0
import { fileURLToPath } from "node:url";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

export default function registerArtesian(pi: ExtensionAPI) {
  if (typeof pi.registerMcpServer !== "function") {
    throw new Error("Artesian requires Pi with native MCP support. Upgrade Pi and reload the package.");
  }

  pi.registerMcpServer("artesian-memory", {
    command: fileURLToPath(new URL("../bin/artesian-mcp", import.meta.url)),
    description: "Search and store project memory with Artesian.",
    exposure: "hidden",
    toolExposure: { "memory.find": "direct", "memory.store": "direct" },
  });
}
