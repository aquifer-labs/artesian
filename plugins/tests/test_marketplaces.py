# SPDX-License-Identifier: Apache-2.0
"""Check both packages and exercise the native hosts when installed."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
PLUGIN = ROOT / "plugins" / "artesian"
SELECTOR = "artesian@aquifer-labs"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


class MarketplaceTests(unittest.TestCase):
    def test_catalogs_select_the_same_executable_and_version(self):
        codex = read(ROOT / ".agents/plugins/marketplace.json")
        claude = read(ROOT / ".claude-plugin/marketplace.json")
        for catalog in [codex, claude]:
            entry, = catalog["plugins"]
            self.assertEqual(f'{entry["name"]}@{catalog["name"]}', SELECTOR)
            source = entry["source"]
            path = source["path"] if isinstance(source, dict) else source
            self.assertEqual((ROOT / path).resolve(), PLUGIN)

        portable = read(PLUGIN / "plugin.json")
        native = read(PLUGIN / ".claude-plugin/plugin.json")
        self.assertEqual(portable["version"], native["version"])
        codex_server = read(PLUGIN / "mcp.json")["mcpServers"]["artesian-memory"]
        claude_server = native["mcpServers"]["artesian-memory"]
        executable = (PLUGIN / codex_server["command"]).resolve()
        self.assertEqual(executable, PLUGIN / "bin/artesian-mcp")
        self.assertEqual(claude_server["command"], "${CLAUDE_PLUGIN_ROOT}/bin/artesian-mcp")
        self.assertTrue(os.access(executable, os.X_OK))

    def setUp(self):
        scratch = tempfile.TemporaryDirectory(prefix="artesian marketplace ")
        self.addCleanup(scratch.cleanup)
        self.cwd = Path(scratch.name)
        codex = self.cwd / "codex"
        codex.mkdir()
        self.env = {
            **os.environ,
            "HOME": str(self.cwd),
            "XDG_CONFIG_HOME": str(self.cwd / "config"),
            "XDG_CACHE_HOME": str(self.cwd / "cache"),
            "CODEX_HOME": str(codex),
            "CLAUDE_CONFIG_DIR": str(self.cwd / "claude"),
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        }

    def command(self, *args):
        result = subprocess.run(
            args, cwd=self.cwd, env=self.env, stdout=subprocess.PIPE,
            encoding="utf-8", timeout=60, check=True,
        )
        return json.loads(result.stdout)

    @unittest.skipUnless(shutil.which("codex"), "Codex CLI required")
    def test_codex_installs_and_resolves_packaged_stdio_command(self):
        self.command("codex", "plugin", "marketplace", "add", str(ROOT), "--json")
        install = self.command("codex", "plugin", "add", SELECTOR, "--json")
        servers = self.command("codex", "mcp", "list", "--json")
        server, = [entry for entry in servers if entry["name"] == "artesian-memory"]
        transport = server["transport"]
        self.assertTrue(server["enabled"])
        self.assertEqual(transport["type"], "stdio")
        command = Path(transport["command"])
        self.assertEqual(command.resolve(), Path(install["installedPath"]).resolve() / "bin/artesian-mcp")
        self.assertTrue(os.access(command, os.X_OK))
        for name in ["ARTESIAN_CONFIG", "ARTESIAN_PLUGIN_AUTO_UPDATE", "XDG_CACHE_HOME", "XDG_CONFIG_HOME"]:
            self.assertIn(name, transport["env_vars"])

    @unittest.skipUnless(shutil.which("claude"), "Claude Code required")
    def test_claude_installs_and_validates_the_server(self):
        for path in [ROOT / ".claude-plugin/marketplace.json", PLUGIN]:
            report = self.command("claude", "plugin", "validate", "--strict", "--json", str(path))
            self.assertTrue(report["success"])
        server, = report["provides"]["mcpServers"]
        self.assertEqual(server["name"], "artesian-memory")
        self.assertEqual(server["type"], "stdio")
        self.command("claude", "plugin", "marketplace", "add", str(ROOT), "--json")
        result = self.command("claude", "plugin", "install", SELECTOR, "--json")
        self.assertEqual(result["pluginId"], SELECTOR)


if __name__ == "__main__":
    unittest.main()
