#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Repository hygiene, SPDX, crate DAG, version parity, and docs CI lints (L1, L3, L4, L5, L16)."""

from collections import Counter, defaultdict
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import tomllib
import unittest


ROOT = Path(__file__).resolve().parents[1]
SPDX_MARKER = "SPDX-License-Identifier: Apache-2.0"

# Tracked prefixes containing generated data, benchmark corpora, or external example fixtures.
SKIP_PREFIXES = (
    "benchmarks/sample-corpus/",
    "benchmarks/large-corpus/",
    "benchmarks/large-source-corpus/",
    "benchmarks/xl-corpus/",
    "benchmarks/session-corpus/",
    "benchmarks/mid-corpus/",
    "benchmarks/mega-corpus/",
    "benchmarks/seed-corpus/",
    "benchmarks/results/",
    "examples/",
)

# Extensions excluded from SPDX header enforcement (data, binary, lock, or format-locked files).
SPDX_SKIP_SUFFIXES = {
    ".bin",
    ".csv",
    ".dll",
    ".dmg",
    ".dylib",
    ".exe",
    ".gif",
    ".icns",
    ".ico",
    ".jpeg",
    ".jpg",
    ".json",
    ".jsonl",
    ".lock",
    ".pdf",
    ".png",
    ".so",
    ".svg",
    ".tar",
    ".tsv",
    ".txt",
    ".webp",
    ".woff",
    ".woff2",
    ".xml",
    ".zip",
}

SPDX_SKIP_NAMES = {
    ".dockerignore",
    ".gitattributes",
    ".gitignore",
    "Cargo.lock",
    "LICENSE",
    "NOTICE",
}

# Exact crate layer assignment for the 15 workspace crates (L3).
# Higher layers may depend on lower layers only; no cycles or unknown crates are permitted.
CRATE_LAYERS = {
    # Layer 0: OS Platform Abstraction Layer (zero internal workspace dependencies).
    "artesian-pal": 0,
    # Layer 1: standalone foundation crates and name-reservation placeholder.
    "aquifer": 1,
    "artesian": 1,
    "artesian-core": 1,
    "artesian-test-support": 1,
    "sandbox": 1,
    # Layer 2: domain control, task spine, and process-agent primitives.
    "artesian-process-agent": 2,
    "headgate": 2,
    "headrace": 2,
    # Layer 3: orchestration, isolated runtime, and retrieval evaluation.
    "basin": 3,
    "flume": 3,
    "gauge": 3,
    # Layer 4: transport server and benchmark harness.
    "artesian-bench": 4,
    "artesian-mcp": 4,
    # Layer 5: top-level CLI / multi-call binary.
    "artesian-cli": 5,
}

# Explicitly forbidden reverse/cross-layer normal dependency edges (defense in depth).
FORBIDDEN_LOW_LAYER_DEPS = {
    "artesian-cli",
    "artesian-mcp",
    "flume",
    "basin",
    "gauge",
}

# Placeholder usernames permitted in anonymized documentation and unit tests (L4).
PLACEHOLDER_USERS = {
    "alice",
    "bob",
    "demo",
    "example",
    "me",
    "u",
    "user",
    "you",
}

# SHA-256 prefixes (16 hex chars) of exact synthetic secret tokens embedded in
# secret-scrubber unit tests (L4). Hashing avoids duplicating secret-like literals here.
ALLOWLISTED_TEST_SECRET_SHA256 = {
    "crates/aquifer/src/harness_import.rs": {"4ac5c1dbbc7ee46b"},
    "crates/artesian-cli/src/candidate_queue.rs": {
        "1a5d44a2dca19669",
        "26c58bfde0c4ce68",
        "8bcac7908eb95041",
        "b4108cde217de62e",
    },
    "crates/artesian-cli/src/import.rs": {"4ac5c1dbbc7ee46b"},
    "crates/artesian-mcp/tests/memory_tools.rs": {
        "5192f1750f842063",
        "745680ebe456c95a",
        "b97b8bb8f007de3f",
    },
    "crates/artesian-process-agent/src/lib.rs": {
        "0607205ffa44c68f",
        "0857d1f42fcbb8a5",
    },
    "plugins/artesian/pi/pi.test.mjs": {
        "26c58bfde0c4ce68",
        "8bcac7908eb95041",
        "b4108cde217de62e",
    },
}

# SHA-256 prefixes (16 hex chars) of exact RFC 1918 / CGNAT example IPs used in
# fallback-URL tests and docs (L4).
ALLOWLISTED_EXAMPLE_IP_SHA256 = {
    "crates/aquifer/src/qdrant.rs": {
        "0546412d61ba57f1",
        "1bed174da5ca2c5d",
        "725b4c8929840ff6",
        "d8380a69ef25e37c",
    },
    "crates/artesian-core/tests/config_contract.rs": {"725b4c8929840ff6"},
    "docs/backends.md": {"725b4c8929840ff6"},
}

# Ratchet cap for pre-existing legacy private identifiers outside plugins/.
# New occurrences anywhere (or any occurrence inside plugins/) fail CI immediately.
LEGACY_PRIVATE_ID_RATCHET = {
    "crates/aquifer/src/task_ref.rs": 30,
    "crates/aquifer/tests/task_spine.rs": 25,
    "crates/artesian-core/tests/tracker_config.rs": 8,
    "crates/artesian-core/src/config.rs": 6,
    "crates/artesian-cli/src/onboard_wizard.rs": 4,
    "crates/artesian-cli/src/compile_corpus.rs": 2,
    "crates/artesian-cli/src/migrate_v2.rs": 2,
    "docs/task-spine.md": 2,
    "crates/artesian-cli/src/main.rs": 1,
    "crates/artesian-mcp/src/lib.rs": 1,
    "docs/memory-constitution.md": 1,
}

SECRET_PATTERNS = {
    "private_key": re.compile(
        r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |ENCRYPTED )?PRIVATE KEY-----"
    ),
    "github_token": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    "openai_key": re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    "anthropic_key": re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b"),
    "slack_token": re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"),
    "aws_access_key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
}

LOCAL_PATH_PATTERN = re.compile(r"/(?:Users|home)/([A-Za-z0-9._-]+)")
PRIVATE_IP_PATTERN = re.compile(
    r"\b(?:"
    r"10\.\d{1,3}\.\d{1,3}\.\d{1,3}|"
    r"192\.168\.\d{1,3}\.\d{1,3}|"
    r"172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}|"
    r"100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}"
    r")\b"
)
PRIVATE_ID_PATTERN = re.compile(r"\b(?:oktech|okdwh|okinf|macray)\b", re.IGNORECASE)

# Regex for Artesian workspace version references in docs and brand SVGs (L5-doc-drift).
STALE_VERSION_RE = re.compile(r"\bv(0\.\d+\.\d+)\b")
# Local historical-context markers evaluated strictly adjacent to each version match
# (~40 chars before / ~25 chars after) instead of skipping entire lines.
HISTORICAL_PREFIX_RE = re.compile(
    r"(?:since|introduced in|added in|fixed in|pre-|rendered at|"
    r"gauge-ci-eval[`,\s]*|changelog[:\s]*|historical[:\s]*)\s*`?\(?$",
    re.IGNORECASE,
)
HISTORICAL_SUFFIX_RE = re.compile(
    r"^\+|^\s*\((?:legacy|historical|deprecated)\)",
    re.IGNORECASE,
)
# Explicit sibling ecosystem packages whose v0.x.y version numbers are independent of Artesian.
SIBLING_ECOSYSTEM_PREFIX_RE = re.compile(
    r"(?:arisoo|ocf|piaduct|artesian-langchain|cellar/artesian/|reports|"
    r"open committed-state format \(`?|han river s-estuary \(`?|lakehouse & observatory, `?|"
    r"sibling target version \*\*`?)\s*`?\(?$",
    re.IGNORECASE,
)
# Exact non-Artesian or illustrative version tokens pinned by (relative_path, line_substring, version).
EXACT_IGNORED_VERSION_CONTEXT = {
    ("docs/brand/aquifer-labs-family.svg", "<!-- Card 2: Arisoo (Han River S-Estuary, v0.5.4) -->", "0.5.4"),
    ("docs/brand/aquifer-labs-family.svg", 'x="841" y="146"', "0.5.4"),  # Arisoo sibling card badge
    ("docs/mcp-troubleshooting.md", "artesian doctor --mcp (v0.5.9)", "0.5.9"),  # Sample drift output
}
# Required inventory of watched docs and brand SVGs (L5-doc-drift fails closed if missing).
REQUIRED_DOC_WATCH_FILES = (
    "README.md",
    "docs/README.md",
    "docs/index.md",
    "docs/onboarding.md",
    "docs/memory.md",
    "docs/roadmap.md",
    "docs/architecture.md",
    "docs/memory-constitution.md",
    "docs/ocf.md",
    "docs/mcp-troubleshooting.md",
    "docs/brand/DESIGN.md",
    "docs/brand/artesian-hero-light.svg",
    "docs/brand/artesian-hero-dark.svg",
    "docs/brand/artesian-badges.svg",
    "docs/brand/artesian-badges-dark.svg",
    "docs/brand/artesian-architecture.svg",
    "docs/brand/artesian-architecture-dark.svg",
    "docs/brand/aquifer-labs-family.svg",
)


def find_stale_doc_versions(rel, line, ws_version):
    """Return stale Artesian v0.x.y version strings found on a single doc line."""
    # Skip sibling ecosystem markdown table rows like `| `arisoo` | **`v0.5.4`** |`
    if re.search(
        r"^\|\s*(?:`(?:arisoo|ocf|piaduct|artesian-langchain)`|OCF\b)",
        line,
        re.IGNORECASE,
    ):
        return []
    stale = []
    for match in STALE_VERSION_RE.finditer(line):
        found = match.group(1)
        if found == ws_version:
            continue
        prefix = line[max(0, match.start() - 48) : match.start()]
        if SIBLING_ECOSYSTEM_PREFIX_RE.search(prefix):
            continue
        if any(
            p == rel and needle in line and ver == found
            for (p, needle, ver) in EXACT_IGNORED_VERSION_CONTEXT
        ):
            continue
        local_before = line[max(0, match.start() - 40) : match.start()]
        local_after = line[match.end() : match.end() + 25]
        if HISTORICAL_PREFIX_RE.search(local_before) or HISTORICAL_SUFFIX_RE.search(local_after):
            continue
        stale.append(found)
    return stale


def token_digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


def tracked_files():
    raw = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT)
    return [Path(entry.decode("utf-8")) for entry in raw.split(b"\0") if entry]


def should_skip_prefix(rel_posix):
    return any(rel_posix.startswith(prefix) for prefix in SKIP_PREFIXES)


def cargo_metadata():
    output = subprocess.check_output(
        ["cargo", "metadata", "--no-deps", "--format-version=1"],
        cwd=ROOT,
        text=True,
    )
    return json.loads(output)


def load_launcher_module():
    launcher = ROOT / "plugins/artesian/bin/artesian-mcp"
    loader = importlib.machinery.SourceFileLoader("artesian_mcp_launcher", str(launcher))
    spec = importlib.util.spec_from_loader("artesian_mcp_launcher", loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


class RepoHygieneLintTests(unittest.TestCase):
    def test_l1_spdx_apache2_headers_present(self):
        missing = []
        for rel in tracked_files():
            full = ROOT / rel
            if not full.is_file():
                continue
            posix = rel.as_posix()
            if should_skip_prefix(posix):
                continue
            if rel.name in SPDX_SKIP_NAMES:
                continue
            if rel.suffix.lower() in SPDX_SKIP_SUFFIXES:
                continue
            try:
                head = "\n".join(full.read_text(encoding="utf-8").splitlines()[:25])
            except UnicodeDecodeError:
                continue
            if SPDX_MARKER not in head:
                missing.append(posix)
        self.assertEqual(
            missing,
            [],
            f"L1 SPDX Apache-2.0 header missing in {len(missing)} file(s): {missing}",
        )

    def test_l3_workspace_crate_dependency_dag(self):
        meta = cargo_metadata()
        packages = {pkg["name"]: pkg for pkg in meta["packages"]}
        ws_names = set(packages)

        unknown = sorted(ws_names - set(CRATE_LAYERS))
        missing = sorted(set(CRATE_LAYERS) - ws_names)
        self.assertEqual(unknown, [], f"L3 undeclared workspace crates: {unknown}")
        self.assertEqual(missing, [], f"L3 stale crates in CRATE_LAYERS: {missing}")

        graph = defaultdict(set)
        violations = []
        for name, pkg in sorted(packages.items()):
            layer = CRATE_LAYERS[name]
            for dep in pkg["dependencies"]:
                dep_name = dep["name"]
                if dep_name not in ws_names or dep.get("kind") == "dev":
                    continue
                graph[name].add(dep_name)
                dep_layer = CRATE_LAYERS[dep_name]
                if dep_layer >= layer:
                    violations.append(
                        f"{name} (L{layer}) -> {dep_name} (L{dep_layer})"
                    )
                if layer <= 1 and dep_name in FORBIDDEN_LOW_LAYER_DEPS:
                    violations.append(
                        f"forbidden foundation edge: {name} -> {dep_name}"
                    )
        self.assertEqual(
            violations,
            [],
            f"L3 crate DAG layer violation(s): {violations}",
        )

        # Explicit DFS cycle check across normal/build workspace edges.
        state = {}  # 0/absent=unvisited, 1=visiting, 2=done

        def visit(node, stack):
            state[node] = 1
            for nxt in sorted(graph[node]):
                if state.get(nxt) == 1:
                    self.fail(f"L3 dependency cycle detected: {' -> '.join(stack + [nxt])}")
                if state.get(nxt, 0) == 0:
                    visit(nxt, stack + [nxt])
            state[node] = 2

        for node in sorted(ws_names):
            if state.get(node, 0) == 0:
                visit(node, [node])

    def test_l4_no_unallowlisted_secrets_paths_private_ips_or_new_private_ids(self):
        secret_hits = []
        path_hits = []
        ip_hits = []
        plugin_private_ids = []
        private_id_counts = Counter()

        for rel in tracked_files():
            full = ROOT / rel
            if not full.is_file():
                continue
            posix = rel.as_posix()
            if should_skip_prefix(posix):
                continue
            if rel.suffix.lower() in {".png", ".svg", ".jpg", ".jpeg", ".lock", ".pdf", ".ico"}:
                continue
            try:
                text = full.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue

            allowed_secrets = ALLOWLISTED_TEST_SECRET_SHA256.get(posix, set())
            allowed_ips = ALLOWLISTED_EXAMPLE_IP_SHA256.get(posix, set())

            for lineno, line in enumerate(text.splitlines(), 1):
                for kind, pattern in SECRET_PATTERNS.items():
                    for match in pattern.finditer(line):
                        if token_digest(match.group(0)) not in allowed_secrets:
                            secret_hits.append(f"{posix}:{lineno} ({kind})")

                for match in LOCAL_PATH_PATTERN.finditer(line):
                    user = match.group(1)
                    if user.lower() not in PLACEHOLDER_USERS:
                        path_hits.append(f"{posix}:{lineno}: {match.group(0)}")

                for match in PRIVATE_IP_PATTERN.finditer(line):
                    ip = match.group(0)
                    if token_digest(ip) not in allowed_ips:
                        ip_hits.append(f"{posix}:{lineno}: {ip}")

                # Never count the ratchet table definition itself.
                if posix == "tests/repo_hygiene_lints.py":
                    continue
                found_ids = PRIVATE_ID_PATTERN.findall(line)
                if found_ids:
                    if posix.startswith("plugins/"):
                        plugin_private_ids.append(f"{posix}:{lineno}: {found_ids}")
                    else:
                        private_id_counts[posix] += len(found_ids)

        ratchet_violations = []
        for posix, count in sorted(private_id_counts.items()):
            cap = LEGACY_PRIVATE_ID_RATCHET.get(posix, 0)
            if count > cap:
                ratchet_violations.append(f"{posix}: {count} > ratchet cap {cap}")

        self.assertEqual(secret_hits, [], f"L4 unexpected secrets: {secret_hits}")
        self.assertEqual(path_hits, [], f"L4 machine-local paths: {path_hits}")
        self.assertEqual(ip_hits, [], f"L4 unallowlisted private IPs: {ip_hits}")
        self.assertEqual(
            plugin_private_ids,
            [],
            f"L4 private identifiers in plugins/: {plugin_private_ids}",
        )
        self.assertEqual(
            ratchet_violations,
            [],
            f"L4 new private identifiers exceed legacy ratchet: {ratchet_violations}",
        )

    def test_l5_single_source_version_parity(self):
        cargo = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))
        ws_version = cargo["workspace"]["package"]["version"]

        plugin_json = json.loads((ROOT / "plugins/artesian/plugin.json").read_text(encoding="utf-8"))
        package_json = json.loads((ROOT / "package.json").read_text(encoding="utf-8"))
        claude_plugin_json = json.loads(
            (ROOT / "plugins/artesian/.claude-plugin/plugin.json").read_text(encoding="utf-8")
        )
        codex_plugin_json = json.loads(
            (ROOT / "plugins/artesian/.codex-plugin/plugin.json").read_text(encoding="utf-8")
        )

        self.assertEqual(package_json["version"], ws_version, "L5 package.json version drift")
        self.assertEqual(plugin_json["version"], ws_version, "L5 plugin.json version drift")
        self.assertEqual(
            claude_plugin_json["version"], ws_version, "L5 .claude-plugin/plugin.json version drift"
        )
        if "version" in codex_plugin_json:
            self.assertEqual(
                codex_plugin_json["version"],
                ws_version,
                "L5 .codex-plugin/plugin.json version drift",
            )

        launcher = load_launcher_module()
        self.assertEqual(
            launcher.VERSION,
            ws_version,
            "L5 plugins/artesian/bin/artesian-mcp VERSION drift",
        )
        # Ensure the launcher's regex accepts the workspace release version.
        self.assertEqual(
            launcher.version_number(ws_version),
            tuple(map(int, ws_version.split("."))),
            "L5 launcher version_number() rejected Cargo.toml version",
        )

        meta = cargo_metadata()
        for pkg in meta["packages"]:
            if pkg["name"] == "artesian":
                continue  # Name-reservation placeholder stays at 0.0.0.
            self.assertEqual(
                pkg["version"],
                ws_version,
                f"L5 crate {pkg['name']} version drift ({pkg['version']} != {ws_version})",
            )

        # Fail-closed check for stale Artesian release-line version mentions across README, docs, and brand SVGs.
        missing_watch = [
            rel for rel in REQUIRED_DOC_WATCH_FILES if not (ROOT / rel).is_file()
        ]
        self.assertEqual(
            missing_watch,
            [],
            f"L5-doc-drift missing required watched doc/asset file(s): {missing_watch}",
        )
        doc_watch_paths = {ROOT / rel for rel in REQUIRED_DOC_WATCH_FILES}
        doc_watch_paths.update((ROOT / "docs").glob("*.md"))
        doc_watch_paths.update((ROOT / "docs/brand").glob("*.svg"))
        doc_drift = []
        for path in sorted(doc_watch_paths):
            rel = path.relative_to(ROOT).as_posix()
            for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                for found in find_stale_doc_versions(rel, line, ws_version):
                    doc_drift.append(
                        f"{rel}:{lineno} mentions v{found} (workspace is v{ws_version})"
                    )
        self.assertEqual(
            doc_drift,
            [],
            f"L5-doc-drift stale workspace version(s): {doc_drift}",
        )

    def test_l5_doc_drift_helper_flags_cross_minor_stale_versions(self):
        # Verify our helper catches stale versions across minor series (e.g. v0.7.9 when ws is v0.8.5),
        # even when unrelated words like "legacy" appear on the same line.
        ws_version = "0.8.5"
        self.assertEqual(
            find_stale_doc_versions("README.md", "Artesian v0.7.9 quickstart", ws_version),
            ["0.7.9"],
        )
        self.assertEqual(
            find_stale_doc_versions(
                "README.md", "Artesian v0.7.9 supports legacy data", ws_version
            ),
            ["0.7.9"],
        )
        self.assertEqual(
            find_stale_doc_versions(
                "README.md",
                "Legacy format (since v0.5.0) — Artesian v0.7.9",
                ws_version,
            ),
            ["0.7.9"],
        )
        self.assertEqual(
            find_stale_doc_versions(
                "README.md",
                "- **`just retrieval` (`gauge-ci-eval`, `v0.8.3`):** ok",
                ws_version,
            ),
            [],
        )
        self.assertEqual(
            find_stale_doc_versions("README.md", "Available in v0.5.24+.", ws_version),
            [],
        )
        self.assertEqual(
            find_stale_doc_versions("README.md", "Introduced in v0.6.0.", ws_version),
            [],
        )

    def test_l16_docs_workflow_uses_strict_mkdocs_build(self):
        workflow = (ROOT / ".github/workflows/docs.yml").read_text(encoding="utf-8")
        build_lines = [
            line.strip()
            for line in workflow.splitlines()
            if "mkdocs build" in line and not line.strip().startswith("#")
        ]
        self.assertTrue(build_lines, "L16 .github/workflows/docs.yml missing mkdocs build step")
        for line in build_lines:
            self.assertIn(
                "--strict",
                line,
                f"L16 mkdocs build must pass --strict in docs.yml: {line!r}",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
