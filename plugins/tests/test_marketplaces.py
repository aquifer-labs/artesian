# SPDX-License-Identifier: Apache-2.0
"""Check the shared package and exercise the native hosts when installed."""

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
        codex_native = read(PLUGIN / ".codex-plugin/plugin.json")["mcpServers"]["artesian-memory"]
        claude_server = native["mcpServers"]["artesian-memory"]
        (name, antigravity_server), = read(PLUGIN / "mcp_config.json")["mcpServers"].items()
        self.assertEqual(name, "artesian-memory")
        launcher = PLUGIN / "bin/run-launcher.mjs"
        self.assertTrue(launcher.is_file())
        self.assertEqual(codex_server["command"], "node")
        self.assertEqual(codex_server["args"], ["${PLUGIN_ROOT}/bin/run-launcher.mjs", "artesian-mcp"])
        self.assertEqual(codex_native["command"], "node")
        self.assertEqual(codex_native["args"], ["${PLUGIN_ROOT}/bin/run-launcher.mjs", "artesian-mcp"])
        self.assertEqual(claude_server["command"], "node")
        self.assertEqual(claude_server["args"], ["${CLAUDE_PLUGIN_ROOT}/bin/run-launcher.mjs", "artesian-mcp"])
        self.assertEqual(antigravity_server["command"], "node")
        self.assertEqual(antigravity_server["args"], ["${PLUGIN_ROOT}/bin/run-launcher.mjs", "artesian-mcp"])
        executable = PLUGIN / "bin/artesian-mcp"
        self.assertTrue(os.access(executable, os.X_OK))
        cli_executable = PLUGIN / "bin/artesian"
        self.assertTrue(os.access(cli_executable, os.X_OK))
        self.assertEqual(native.get("hooks"), "./.claude-plugin/hooks.json")
        self.assertTrue((PLUGIN / ".claude-plugin/hooks.json").is_file())
        self.assertTrue((PLUGIN / "hooks.json").is_file())

    def test_unified_launcher_prefers_compatible_system_binary_and_avoids_recursion(self):
        fake_bin = self.cwd / "fake-bin"
        fake_bin.mkdir()
        fake_artesian = fake_bin / "artesian"
        fake_artesian.write_text(
            "#!/bin/sh\n"
            'if [ "$1" = "--version" ]; then echo "artesian 0.6.99"; exit 0; fi\n'
            'echo "args:$*"\n',
            encoding="utf-8",
        )
        fake_artesian.chmod(0o755)
        env = {
            **self.env,
            "PATH": f"{PLUGIN / 'bin'}:{fake_bin}:{self.env.get('PATH', '')}",
            "ARTESIAN_BIN": str(fake_artesian),
        }
        prep = subprocess.run(
            [str(PLUGIN / "bin/artesian-mcp"), "--prepare"],
            cwd=self.cwd, env=env, capture_output=True, encoding="utf-8", timeout=15,
        )
        self.assertEqual(prep.returncode, 0, prep.stderr)
        self.assertEqual(prep.stdout.strip(), "artesian plugin runtime ready: 0.6.99")
        cli = subprocess.run(
            [str(PLUGIN / "bin/artesian"), "hooks", "claude", "session-start"],
            cwd=self.cwd, env=env, capture_output=True, encoding="utf-8", timeout=15,
        )
        self.assertEqual(cli.returncode, 0, cli.stderr)
        self.assertEqual(cli.stdout.strip(), "args:hooks claude session-start")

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

    def command(self, *args, json_output=True):
        result = subprocess.run(
            args, cwd=self.cwd, env=self.env, capture_output=True,
            encoding="utf-8", timeout=60,
        )
        self.assertEqual(
            result.returncode, 0,
            f"{args}\nstdout\n{result.stdout}\nstderr\n{result.stderr}",
        )
        return json.loads(result.stdout) if json_output else result.stdout

    @unittest.skipUnless(shutil.which("agy"), "Antigravity CLI required")
    def test_antigravity_validates_and_installs_the_server(self):
        report = self.command("agy", "plugin", "validate", "--strict", "--json", str(PLUGIN))
        self.assertEqual(report["name"], "artesian")
        self.assertEqual(report["components"]["mcpServers"], 1)
        self.assertFalse([
            finding for finding in report["findings"]
            if finding["severity"] in {"error", "warning"}
        ])

        self.command("agy", "plugin", "install", str(PLUGIN), json_output=False)
        installed_plugins = self.command("agy", "plugin", "list", "--json")
        plugin, = [entry for entry in installed_plugins if entry["name"] == "artesian"]
        self.assertTrue(plugin["enabled"])
        self.assertEqual(plugin["mcpServers"], ["artesian-memory"])
        installed = Path(plugin["path"]).resolve()
        self.assertTrue(installed.is_relative_to(self.cwd.resolve()))
        self.assertEqual(read(installed / "mcp_config.json"), read(PLUGIN / "mcp_config.json"))
        self.assertTrue(os.access(installed / "bin/artesian-mcp", os.X_OK))

    @unittest.skipUnless(shutil.which("codex"), "Codex CLI required")
    def test_codex_installs_and_resolves_packaged_stdio_command(self):
        self.command("codex", "plugin", "marketplace", "add", str(ROOT), "--json")
        install = self.command("codex", "plugin", "add", SELECTOR, "--json")
        servers = self.command("codex", "mcp", "list", "--json")
        server, = [entry for entry in servers if entry["name"] == "artesian-memory"]
        transport = server["transport"]
        self.assertTrue(server["enabled"])
        self.assertEqual(transport["type"], "stdio")
        self.assertEqual(transport["command"], "node")
        installed_root = Path(install["installedPath"]).resolve()
        self.assertEqual(Path(transport["args"][0]).resolve(), installed_root / "bin/run-launcher.mjs")
        self.assertEqual(transport["args"][1:], ["artesian-mcp"])
        self.assertTrue(os.access(installed_root / "bin/artesian-mcp", os.X_OK))
        for name in ["ARTESIAN_CONFIG", "ARTESIAN_PLUGIN_TOOLSET", "ARTESIAN_PLUGIN_AUTO_UPDATE", "XDG_CACHE_HOME", "XDG_CONFIG_HOME"]:
            self.assertIn(name, transport["env_vars"])

    @unittest.skipUnless(shutil.which("claude"), "Claude Code required")
    def test_claude_installs_and_validates_the_server(self):
        for path in [ROOT / ".claude-plugin/marketplace.json", PLUGIN]:
            report = self.command("claude", "plugin", "validate", "--json", str(path))
            self.assertTrue(report["success"], report)
            if "manifest" in report:
                self.assertEqual(report["manifest"]["errors"], [])
                self.assertEqual(report["manifest"]["warnings"], [])
            for item in report.get("contents", []):
                self.assertEqual(item["errors"], [])
                if item.get("type") == "hooks":
                    self.assertEqual(item["warnings"], [])
        server, = report["provides"]["mcpServers"]
        self.assertEqual(server["name"], "artesian-memory")
        self.assertEqual(server["type"], "stdio")
        hook_events = {hook["event"] for hook in report["provides"]["hooks"]}
        self.assertEqual(hook_events, {"PreCompact", "SessionStart", "Stop", "UserPromptSubmit"})
        self.command("claude", "plugin", "marketplace", "add", str(ROOT), "--json")
        result = self.command("claude", "plugin", "install", SELECTOR, "--json")
        self.assertEqual(result["pluginId"], SELECTOR)


if __name__ == "__main__":
    unittest.main()
