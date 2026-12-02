<!-- SPDX-License-Identifier: Apache-2.0 -->

# Development

Artesian follows a small-workspace version of the structure used by mature Rust repositories such
as OpenAI Codex, Zed, Polars, and Ruff: domain crates under `crates/`, shared workspace
dependencies, crate-level integration tests, and repo-level command aliases.

## Layout

- Production code lives under `crates/<crate>/src`.
- Public contract and integration tests live under `crates/<crate>/tests`.
- Shared test-only utilities live in `crates/artesian-test-support` and are never published.
- Future fixture-heavy tests should use `tests/fixtures` or `test_data` inside the owning crate.
- Repository-level tooling lives in `.cargo/`, `.config/`, `rustfmt.toml`, `clippy.toml`, and
  `justfile`.

## Testing a change

Start with the smallest check that exercises the reported behavior. Record the
test name and failure on the base revision. Run that check again after the fix.

| Change | Targeted check |
| --- | --- |
| CLI commands and exit status | Run `cargo test -p artesian-cli --test cli <test_name>`. Use a temporary config and storage root for a command-line reproduction. |
| MCP request or response | Run `cargo test -p artesian-mcp --test memory_tools <test_name>`. For protocol or startup changes, exercise a real stdio client through initialization and the affected request. |
| Memory and storage | Run the owning `aquifer` test with the relevant feature enabled. For changes to a database operation, use a disposable instance or collection and inspect the persisted result. |
| Host plugins and launchers | Run `just plugins`. The marketplace tests exercise installed Codex and Claude clients when available and report skips otherwise. |
| Retrieval and ranking | Run `just retrieval`. Inspect the summary in `target/gauge-retrieval-regression/` for changes to recall and project isolation. |

Use the same inputs and settings when comparing correctness, performance or memory
use across revisions. CI runs `just ci` on Linux. It requires stable Rust with
Clippy and rustfmt, Python 3 and Node.js (24 on CI). With `just` installed, run
the same command locally. Without it, run the recipes below in order.

```shell
cargo fmt --all --check
python3 -B -m doctest .github/scripts/pr_evidence.py
python3 -B tests/test_plugin_launcher.py
python3 -B plugins/tests/test_marketplaces.py
node --test plugins/artesian/pi/pi.test.mjs
cargo check --locked -p aquifer --no-default-features --features qdrant
cargo test --locked -p aquifer --no-default-features
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace
cargo test --workspace --all-features
cargo run -p gauge --features ci-eval --bin gauge-ci-eval -- --summary-dir target/gauge-retrieval-regression
cargo build --workspace
cargo build --workspace --all-features
```

The full suite also reports ignored tests. For example, live Qdrant tests need an
explicit `QDRANT_URL`. Run the relevant live test on a test backend when the fix
depends on server behavior. Include its result or the reason it was skipped in the PR.

MCP orchestration tests can read quota state from the active agent profile. If a
turn-limit test reports `quota-checkpoint`, rerun it in a clean test profile.
The quota tests in `flume` supply their own fixtures.

## Diagrams

Hero diagrams live in `docs/diagrams/*.mmd` and are rendered to committed PNGs:

```shell
just diagrams
```

The target uses `npx -y @mermaid-js/mermaid-cli`, so no global Mermaid install is required. The
renderer needs Node.js and a working headless Chromium/Puppeteer runtime; on CI this is provided
by `ubuntu-latest`, while local Linux systems may need Chromium runtime libraries from the
distribution package manager.
