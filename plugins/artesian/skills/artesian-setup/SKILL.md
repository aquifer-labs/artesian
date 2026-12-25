---
name: artesian-setup
description: Configure, validate, and troubleshoot Artesian memory, MCP plugin wiring, and hooks.
---
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Artesian Setup

Use this skill when setting up, checking, or repairing Artesian memory for a project or user environment.

## Quick Verification Flow

1. Preview onboarding changes without modifying files or configs:

   ```sh
   artesian onboard --dry-run
   ```

2. Verify MCP registrations, plugin bundle integrity (`rules/`, `skills/`, `hooks.json` schema, and `bin/artesian-mcp` version parity), running servers, and config resolution:

   ```sh
   artesian doctor --mcp
   ```

3. If a native plugin is out of date or missing `rules/`, `skills/`, or valid `hooks.json`, sync it atomically:

   ```sh
   artesian update
   ```

## Guardrails

- Run dry-run previews before applying changes to existing configs or collections.
- Never overwrite or delete unrelated MCP entries, hooks, or existing memory data.
- Never commit secrets, API keys, or machine-local paths to version control.
- Do not switch an existing collection's embedding model in place; use migration workflows instead.
