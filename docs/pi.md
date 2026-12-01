<!-- SPDX-License-Identifier: Apache-2.0 -->

# Artesian memory for Pi

Install the Git package with Pi's native package manager.

```sh
pi install git:github.com/aquifer-labs/artesian
```

Open Pi or run `/reload`, then open `/mcp` and select `artesian-memory`. Its two directly callable tools are `mcp__artesian_memory__memory_find` and `mcp__artesian_memory__memory_store`. The package registers the bundled launcher on every extension load. Pi manages its connection for the session. A same-name server in your Pi `mcp.json` takes precedence. The shell command `pi mcp list` reads static configuration only, so use the in-session view to check this package.

The extension uses Pi's built-in MCP support, introduced in 0.99.0. The package was tested with Pi 1.7.0. The launcher requires Python 3.9 or later and supports Apple Silicon macOS and x86-64 Linux with glibc 2.39 or later. To select an existing backend, set `ARTESIAN_CONFIG` to an absolute path or place the configuration at `$XDG_CONFIG_HOME/artesian/artesian.toml` (default `~/.config/artesian/artesian.toml`). Without either, the launcher uses file-backed memory in `~/.artesian/plugin-memory`.

## Updates

For a persistent installation, update this package and run `/reload` in open sessions.

```sh
pi update git:github.com/aquifer-labs/artesian
```

For automatic checks at launch and on `/reload`, use Pi's ephemeral package mode as your launch command:

```sh
pi -e git:github.com/aquifer-labs/artesian
```

Use one of these modes. The unpinned Git source follows the upstream default branch. An explicit tag or commit keeps that revision. Pi caches ephemeral packages for offline use.

The shared launcher checks for a compatible stable Artesian runtime at most once a day after installation. It verifies the release archive and executable version before activation and falls back to the cached runtime when an update fails. To select the version pinned by the plugin, set `ARTESIAN_PLUGIN_AUTO_UPDATE=0` or create an empty file at `$XDG_CONFIG_HOME/artesian/disable-plugin-updates` (default `~/.config/artesian/disable-plugin-updates`).

See the [Pi package guide](https://docs.pi.dev/latest/packages) and [MCP guide](https://docs.pi.dev/latest/mcp).
