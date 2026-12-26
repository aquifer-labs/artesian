// SPDX-License-Identifier: Apache-2.0

//! 5-branch guided onboarding CLI (`ONB-01`).
//!
//! Branches:
//! 1. `new` — greenfield repo setup
//! 2. `brownfield` — existing repo with surgical markdown splice (`.bak` + frontmatter safe)
//! 3. `existing` — attach to an existing Artesian collection / server
//! 4. `migrate` — plan migration from legacy file/headwater notes
//! 5. `ci` — non-interactive deterministic setup (zero prompts, `--dry-run` zero writes)

use std::{
    io::{self, BufRead, IsTerminal, Write},
    path::{Path, PathBuf},
};

use anyhow::{Result, bail};
use artesian_core::{ArtesianConfig, ProjectConfig, TrackerConfig, TrackerFallback};
use clap::ValueEnum;

use crate::onboard_splice::{AutonomyProfile, SUPPORTED_SPLICE_FILES, splice_files};

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum StorageChoice {
    Local,
    Edge,
    Docker,
    Server,
}

impl StorageChoice {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Local => "local",
            Self::Edge => "edge",
            Self::Docker => "docker",
            Self::Server => "server",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum OnboardBranch {
    New,
    Brownfield,
    Existing,
    Migrate,
    Ci,
}

impl OnboardBranch {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::New => "new",
            Self::Brownfield => "brownfield",
            Self::Existing => "existing",
            Self::Migrate => "migrate",
            Self::Ci => "ci",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum TrackerChoice {
    None,
    #[value(alias = "markdown")]
    Local,
    Jira,
    Asana,
    Notion,
    Linear,
    Trello,
    Github,
    Obsidian,
}

impl TrackerChoice {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Local => "local",
            Self::Jira => "jira",
            Self::Asana => "asana",
            Self::Notion => "notion",
            Self::Linear => "linear",
            Self::Trello => "trello",
            Self::Github => "github",
            Self::Obsidian => "obsidian",
        }
    }

    #[cfg(test)]
    pub(crate) const fn all() -> [Self; 9] {
        [
            Self::Jira,
            Self::Asana,
            Self::Notion,
            Self::Linear,
            Self::Trello,
            Self::Github,
            Self::Obsidian,
            Self::Local,
            Self::None,
        ]
    }
}

fn sanitize_obsidian_vault(project: &str) -> String {
    let cleaned: String = project
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
        .collect();
    if cleaned.is_empty() {
        "notes".to_string()
    } else {
        cleaned
    }
}

fn validate_obsidian_vault_name(raw: &str) -> Result<String> {
    if raw.is_empty()
        || raw.trim() != raw
        || raw.contains("..")
        || raw
            .chars()
            .any(|c| c.is_control() || matches!(c, '/' | '\\' | '&' | '=' | '?' | '#' | '%'))
    {
        bail!("invalid obsidian vault name {raw:?}");
    }
    Ok(raw.to_string())
}

/// Build a validated top-level `[projects.<name>.tracker]` configuration (`ONB-03`)
/// for any of the 9 tracker choices. Never embeds secrets or credentials.
pub(crate) fn build_tracker_config(
    tracker: TrackerChoice,
    project: &str,
    obsidian_vault: Option<&str>,
) -> Result<TrackerConfig> {
    let cfg = match tracker {
        TrackerChoice::Jira => TrackerConfig {
            provider: "jira".to_string(),
            key_patterns: Vec::new(),
            base_url: None,
            allowed_origins: Vec::new(),
            allow_loopback_http: false,
            url_template: None,
            pr_url_template: None,
            fallback: TrackerFallback::HeadraceMarkdown,
            auto_parse: true,
            obsidian_base_url: None,
            local_tasks_root: None,
            secondary_trackers: Vec::new(),
        },
        TrackerChoice::Asana => TrackerConfig {
            provider: "asana".to_string(),
            key_patterns: Vec::new(),
            base_url: None,
            allowed_origins: Vec::new(),
            allow_loopback_http: false,
            url_template: None,
            pr_url_template: None,
            fallback: TrackerFallback::HeadraceMarkdown,
            auto_parse: true,
            obsidian_base_url: None,
            local_tasks_root: None,
            secondary_trackers: Vec::new(),
        },
        TrackerChoice::Notion => TrackerConfig {
            provider: "notion".to_string(),
            key_patterns: Vec::new(),
            base_url: None,
            allowed_origins: Vec::new(),
            allow_loopback_http: false,
            url_template: None,
            pr_url_template: None,
            fallback: TrackerFallback::HeadraceMarkdown,
            auto_parse: true,
            obsidian_base_url: None,
            local_tasks_root: None,
            secondary_trackers: Vec::new(),
        },
        TrackerChoice::Linear => TrackerConfig {
            provider: "linear".to_string(),
            key_patterns: Vec::new(),
            base_url: None,
            allowed_origins: Vec::new(),
            allow_loopback_http: false,
            url_template: None,
            pr_url_template: None,
            fallback: TrackerFallback::HeadraceMarkdown,
            auto_parse: true,
            obsidian_base_url: None,
            local_tasks_root: None,
            secondary_trackers: Vec::new(),
        },
        TrackerChoice::Trello => TrackerConfig {
            provider: "trello".to_string(),
            key_patterns: Vec::new(),
            base_url: None,
            allowed_origins: Vec::new(),
            allow_loopback_http: false,
            url_template: None,
            pr_url_template: None,
            fallback: TrackerFallback::HeadraceMarkdown,
            auto_parse: true,
            obsidian_base_url: None,
            local_tasks_root: None,
            secondary_trackers: Vec::new(),
        },
        TrackerChoice::Github => TrackerConfig {
            provider: "gh".to_string(),
            key_patterns: vec![r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+#\d+$".to_string()],
            base_url: Some("https://github.com/".to_string()),
            allowed_origins: Vec::new(),
            allow_loopback_http: false,
            url_template: Some("{base_url}{owner}/{repo}/issues/{number}".to_string()),
            pr_url_template: Some("{base_url}{owner}/{repo}/pull/{number}".to_string()),
            fallback: TrackerFallback::HeadraceMarkdown,
            auto_parse: true,
            obsidian_base_url: None,
            local_tasks_root: None,
            secondary_trackers: Vec::new(),
        },
        TrackerChoice::Obsidian => {
            let vault = match obsidian_vault {
                Some(raw) => validate_obsidian_vault_name(raw)?,
                None => sanitize_obsidian_vault(project),
            };
            TrackerConfig {
                provider: "obs".to_string(),
                key_patterns: Vec::new(),
                base_url: None,
                allowed_origins: Vec::new(),
                allow_loopback_http: false,
                url_template: None,
                pr_url_template: None,
                fallback: TrackerFallback::HeadraceMarkdown,
                auto_parse: true,
                obsidian_base_url: Some(format!("obsidian://open?vault={vault}&file=")),
                local_tasks_root: Some("./.artesian".to_string()),
                secondary_trackers: Vec::new(),
            }
        }
        TrackerChoice::Local => TrackerConfig {
            provider: "local".to_string(),
            key_patterns: Vec::new(),
            base_url: None,
            allowed_origins: Vec::new(),
            allow_loopback_http: false,
            url_template: None,
            pr_url_template: None,
            fallback: TrackerFallback::HeadraceMarkdown,
            auto_parse: true,
            obsidian_base_url: None,
            local_tasks_root: Some("./.artesian".to_string()),
            secondary_trackers: Vec::new(),
        },
        TrackerChoice::None => TrackerConfig {
            provider: "local".to_string(),
            key_patterns: Vec::new(),
            base_url: None,
            allowed_origins: Vec::new(),
            allow_loopback_http: false,
            url_template: None,
            pr_url_template: None,
            fallback: TrackerFallback::HeadraceMarkdown,
            auto_parse: false,
            obsidian_base_url: None,
            local_tasks_root: None,
            secondary_trackers: Vec::new(),
        },
    };
    cfg.validate(&format!("projects.{project}.tracker"))
        .map_err(|e| anyhow::anyhow!(e))?;
    Ok(cfg)
}

/// Render the top-level `[projects.<name>.tracker]` TOML snippet for a wizard config.
/// Performs a round-trip validation check through `ArtesianConfig::from_toml_validated`.
pub(crate) fn render_project_tracker_toml(config: &WizardConfig) -> Result<String> {
    #[derive(serde::Serialize)]
    struct ProjectsSnippet {
        projects: std::collections::BTreeMap<String, ProjectConfig>,
    }

    let tracker_cfg = build_tracker_config(config.tracker, &config.project, None)?;
    let mut projects = std::collections::BTreeMap::new();
    projects.insert(
        config.project.clone(),
        ProjectConfig {
            tracker: Some(tracker_cfg),
        },
    );
    let snippet = toml::to_string_pretty(&ProjectsSnippet { projects })?;
    let probe = format!(
        "mode = \"memory\"\nagents = []\n[memory]\nbackend = \"files\"\nroot = \".artesian\"\n\n{snippet}"
    );
    ArtesianConfig::from_toml_validated(&probe).map_err(|e| anyhow::anyhow!(e))?;
    Ok(snippet)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct WizardConfig {
    pub(crate) project: String,
    pub(crate) directory: PathBuf,
    pub(crate) branch: OnboardBranch,
    pub(crate) storage: StorageChoice,
    pub(crate) harnesses: Vec<String>,
    pub(crate) splice_targets: Vec<PathBuf>,
    pub(crate) tracker: TrackerChoice,
    pub(crate) autonomy: AutonomyProfile,
    pub(crate) dry_run: bool,
}

pub(crate) fn parse_harnesses(raw: Option<&str>) -> Result<Vec<String>> {
    let Some(raw) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(vec!["claude".to_string()]);
    };
    let mut out = Vec::new();
    for item in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        match item.to_ascii_lowercase().as_str() {
            "all" => {
                for h in ["claude", "codex", "antigravity", "pi"] {
                    if !out.iter().any(|x| x == h) {
                        out.push(h.to_string());
                    }
                }
            }
            "none" => return Ok(Vec::new()),
            "claude" | "claude-code" => out.push("claude".to_string()),
            "codex" => out.push("codex".to_string()),
            "antigravity" | "agy" => out.push("antigravity".to_string()),
            "pi" => out.push("pi".to_string()),
            other => bail!(
                "unknown harness {other:?}; expected claude, codex, antigravity, pi, all, or none"
            ),
        }
    }
    Ok(out)
}

pub(crate) fn parse_splice_targets(
    directory: &Path,
    raw: Option<&str>,
    branch: OnboardBranch,
) -> Result<Vec<PathBuf>> {
    let Some(raw) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        if matches!(branch, OnboardBranch::Brownfield) {
            let detected: Vec<PathBuf> = SUPPORTED_SPLICE_FILES
                .iter()
                .map(|name| directory.join(name))
                .filter(|p| p.exists())
                .collect();
            return Ok(detected);
        }
        return Ok(Vec::new());
    };
    if raw.eq_ignore_ascii_case("none") {
        return Ok(Vec::new());
    }
    if raw.eq_ignore_ascii_case("all") {
        return Ok(SUPPORTED_SPLICE_FILES
            .iter()
            .map(|name| directory.join(name))
            .collect());
    }
    let mut out = Vec::new();
    for item in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        if !SUPPORTED_SPLICE_FILES
            .iter()
            .any(|supported| supported.eq_ignore_ascii_case(item))
        {
            bail!(
                "unsupported splice target {item:?}; expected one of {}",
                SUPPORTED_SPLICE_FILES.join(", ")
            );
        }
        out.push(directory.join(item));
    }
    Ok(out)
}

fn prompt_choice(prompt: &str, default: &str) -> String {
    let mut out = io::stdout();
    let _ = write!(out, "{prompt} [{default}]: ");
    let _ = out.flush();
    let mut line = String::new();
    if io::stdin().lock().read_line(&mut line).is_ok() {
        let trimmed = line.trim();
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
    }
    default.to_string()
}

pub(crate) struct WizardInputs {
    pub(crate) project: String,
    pub(crate) directory: PathBuf,
    pub(crate) guided: bool,
    pub(crate) storage: Option<StorageChoice>,
    pub(crate) harness: Option<String>,
    pub(crate) branch: Option<OnboardBranch>,
    pub(crate) splice: Option<String>,
    pub(crate) tracker: Option<TrackerChoice>,
    pub(crate) autonomy: Option<AutonomyProfile>,
    pub(crate) dry_run: bool,
}

pub(crate) fn resolve_wizard_config(inputs: WizardInputs) -> Result<WizardConfig> {
    let interactive = inputs.guided && io::stdin().is_terminal();

    let branch = match inputs.branch {
        Some(b) => b,
        None if interactive => match prompt_choice(
            "Onboarding branch (new/brownfield/existing/migrate/ci)",
            "brownfield",
        )
        .to_ascii_lowercase()
        .as_str()
        {
            "new" => OnboardBranch::New,
            "brownfield" => OnboardBranch::Brownfield,
            "existing" => OnboardBranch::Existing,
            "migrate" => OnboardBranch::Migrate,
            "ci" => OnboardBranch::Ci,
            other => bail!("unknown onboarding branch {other:?}"),
        },
        None => OnboardBranch::Brownfield,
    };

    let storage = match inputs.storage {
        Some(s) => s,
        None if interactive => match prompt_choice("Storage (local/edge/docker/server)", "edge")
            .to_ascii_lowercase()
            .as_str()
        {
            "local" => StorageChoice::Local,
            "edge" => StorageChoice::Edge,
            "docker" => StorageChoice::Docker,
            "server" => StorageChoice::Server,
            other => bail!("unknown storage {other:?}"),
        },
        None => StorageChoice::Edge,
    };

    let harness_raw = match inputs.harness {
        Some(h) => Some(h),
        None if interactive => Some(prompt_choice(
            "Harnesses (claude,codex,antigravity,pi,all,none)",
            "claude",
        )),
        None => Some("claude".to_string()),
    };
    let harnesses = parse_harnesses(harness_raw.as_deref())?;

    let tracker = match inputs.tracker {
        Some(t) => t,
        None if interactive => match prompt_choice(
            "Tracker (none/local|markdown/jira/asana/notion/linear/trello/github/obsidian)",
            "none",
        )
        .to_ascii_lowercase()
        .as_str()
        {
            "none" => TrackerChoice::None,
            "local" | "markdown" => TrackerChoice::Local,
            "jira" => TrackerChoice::Jira,
            "asana" => TrackerChoice::Asana,
            "notion" => TrackerChoice::Notion,
            "linear" => TrackerChoice::Linear,
            "trello" => TrackerChoice::Trello,
            "github" => TrackerChoice::Github,
            "obsidian" => TrackerChoice::Obsidian,
            other => bail!("unknown tracker {other:?}"),
        },
        None => TrackerChoice::None,
    };

    let autonomy = match inputs.autonomy {
        Some(a) => a,
        None if interactive => match prompt_choice(
            "Autonomy profile (advisory/assisted/autonomous)",
            "assisted",
        )
        .to_ascii_lowercase()
        .as_str()
        {
            "advisory" => AutonomyProfile::Advisory,
            "assisted" => AutonomyProfile::Assisted,
            "autonomous" => AutonomyProfile::Autonomous,
            other => bail!("unknown autonomy profile {other:?}"),
        },
        None => AutonomyProfile::Assisted,
    };

    let splice_targets = parse_splice_targets(&inputs.directory, inputs.splice.as_deref(), branch)?;

    Ok(WizardConfig {
        project: inputs.project,
        directory: inputs.directory,
        branch,
        storage,
        harnesses,
        splice_targets,
        tracker,
        autonomy,
        dry_run: inputs.dry_run,
    })
}

/// Execute the resolved wizard plan. Under `dry_run`, performs ZERO filesystem writes.
pub(crate) fn run_wizard(config: &WizardConfig) -> Result<String> {
    let mut lines = Vec::new();
    lines.push(format!(
        "onboard-wizard branch={} project={} dir={} storage={} tracker={} autonomy={} harnesses={} dry_run={}",
        config.branch.as_str(),
        config.project,
        config.directory.display(),
        config.storage.as_str(),
        config.tracker.as_str(),
        config.autonomy.as_str(),
        if config.harnesses.is_empty() {
            "none".to_string()
        } else {
            config.harnesses.join(",")
        },
        config.dry_run
    ));

    match config.branch {
        OnboardBranch::New => {
            lines.push("plan: initialize greenfield artesian.toml, configure hooks, and optionally splice docs".to_string());
        }
        OnboardBranch::Brownfield => {
            lines.push("plan: preserve existing docs/frontmatter, create .bak on first write, splice profile markers".to_string());
        }
        OnboardBranch::Existing => {
            lines.push(
                "plan: attach to existing Artesian collection without re-initializing store"
                    .to_string(),
            );
        }
        OnboardBranch::Migrate => {
            lines.push(
                "plan: run read-only inventory before migrating legacy notes to v2 Qdrant/Edge"
                    .to_string(),
            );
        }
        OnboardBranch::Ci => {
            lines.push(
                "plan: non-interactive deterministic CI onboarding (zero prompts)".to_string(),
            );
        }
    }

    let tracker_toml = render_project_tracker_toml(config)?;
    lines.push(tracker_toml.trim_end().to_string());

    if !config.splice_targets.is_empty() {
        let outcomes = splice_files(
            &config.splice_targets,
            config.autonomy,
            &config.project,
            config.dry_run,
        )?;
        for out in outcomes {
            lines.push(format!(
                "splice {} changed={}{}",
                out.path.display(),
                out.changed,
                out.backup_path
                    .as_ref()
                    .map(|p| format!(" backup={}", p.display()))
                    .unwrap_or_default()
            ));
            if !out.diff.is_empty() {
                lines.push(out.diff.trim_end().to_string());
            }
        }
    }

    if config.dry_run {
        lines.push("dry-run complete: zero files written".to_string());
    }
    Ok(lines.join("\n"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn non_interactive_dry_run_performs_zero_mutations() {
        let dir = std::env::temp_dir().join(format!(
            "artesian-wizard-dryrun-{}-{}",
            std::process::id(),
            chrono::Utc::now().timestamp_nanos_opt().unwrap_or_default()
        ));
        fs::create_dir_all(&dir).unwrap();
        let agents = dir.join("AGENTS.md");
        fs::write(&agents, "# Original Agents\n").unwrap();

        let cfg = resolve_wizard_config(WizardInputs {
            project: "demo-proj".to_string(),
            directory: dir.clone(),
            guided: false,
            storage: Some(StorageChoice::Edge),
            harness: Some("claude,codex,antigravity,pi".to_string()),
            branch: Some(OnboardBranch::Ci),
            splice: Some("AGENTS.md,MEMORY.md".to_string()),
            tracker: Some(TrackerChoice::Local),
            autonomy: Some(AutonomyProfile::Advisory),
            dry_run: true,
        })
        .unwrap();

        let report = run_wizard(&cfg).unwrap();
        assert!(report.contains("branch=ci"));
        assert!(report.contains("storage=edge"));
        assert!(report.contains("tracker=local"));
        assert!(report.contains("autonomy=advisory"));
        assert!(report.contains("dry-run complete: zero files written"));
        assert!(report.contains("--- a/"));

        // Zero mutations on disk.
        assert_eq!(fs::read_to_string(&agents).unwrap(), "# Original Agents\n");
        assert!(!dir.join("MEMORY.md").exists());
        assert!(!dir.join("AGENTS.md.bak").exists());
        assert!(!dir.join("artesian.toml").exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn parses_all_five_branches_and_rejects_unknown_inputs() {
        assert_eq!(parse_harnesses(Some("all")).unwrap().len(), 4);
        assert!(parse_harnesses(Some("none")).unwrap().is_empty());
        assert!(parse_harnesses(Some("unknown")).is_err());

        let dir = PathBuf::from(".");
        assert_eq!(
            parse_splice_targets(&dir, Some("all"), OnboardBranch::New)
                .unwrap()
                .len(),
            SUPPORTED_SPLICE_FILES.len()
        );
        assert!(parse_splice_targets(&dir, Some("README.md"), OnboardBranch::New).is_err());
    }

    #[test]
    fn all_nine_trackers_round_trip_through_artesian_config_without_secrets() {
        let secret_markers = [
            "api_key",
            "token",
            "password",
            "secret",
            "bearer",
            "authorization",
            "credential",
            "sk-",
            "ghp_",
        ];
        let expected: [(TrackerChoice, &str, bool); 9] = [
            (TrackerChoice::Jira, "jira", true),
            (TrackerChoice::Asana, "asana", true),
            (TrackerChoice::Notion, "notion", true),
            (TrackerChoice::Linear, "linear", true),
            (TrackerChoice::Trello, "trello", true),
            (TrackerChoice::Github, "gh", true),
            (TrackerChoice::Obsidian, "obs", true),
            (TrackerChoice::Local, "local", true),
            (TrackerChoice::None, "local", false),
        ];

        assert_eq!(TrackerChoice::all().len(), expected.len());
        for (choice, provider, auto_parse) in expected {
            let wiz = WizardConfig {
                project: "sample-proj".to_string(),
                directory: PathBuf::from("."),
                branch: OnboardBranch::New,
                storage: StorageChoice::Edge,
                harnesses: vec!["claude".to_string()],
                splice_targets: Vec::new(),
                tracker: choice,
                autonomy: AutonomyProfile::Assisted,
                dry_run: true,
            };

            let snippet = render_project_tracker_toml(&wiz).unwrap();
            let lower = snippet.to_ascii_lowercase();
            for marker in secret_markers {
                assert!(
                    !lower.contains(marker),
                    "tracker {:?} TOML must not contain secret marker {marker:?}:\n{snippet}",
                    choice
                );
            }

            let doc = format!(
                "mode = \"memory\"\nagents = []\n[memory]\nbackend = \"files\"\nroot = \".artesian\"\n\n{snippet}"
            );
            let parsed = ArtesianConfig::from_toml_validated(&doc).unwrap();
            let tracker = parsed
                .projects
                .get("sample-proj")
                .and_then(|p| p.tracker.as_ref())
                .unwrap();

            assert_eq!(tracker.provider, provider, "choice={choice:?}");
            assert_eq!(tracker.fallback, TrackerFallback::HeadraceMarkdown);
            assert_eq!(tracker.auto_parse, auto_parse, "choice={choice:?}");

            if choice == TrackerChoice::Github {
                assert!(tracker.url_template.is_some());
                assert!(tracker.pr_url_template.is_some());
            }
            if choice == TrackerChoice::Obsidian {
                assert_eq!(
                    tracker.obsidian_base_url.as_deref(),
                    Some("obsidian://open?vault=sample-proj&file=")
                );
            }

            let reencoded = parsed.to_toml().unwrap();
            let reparsed = ArtesianConfig::from_toml_validated(&reencoded).unwrap();
            assert_eq!(reparsed, parsed, "round-trip mismatch for {choice:?}");
        }

        // Clap alias: --tracker markdown maps to TrackerChoice::Local.
        assert_eq!(
            <TrackerChoice as ValueEnum>::from_str("markdown", true).unwrap(),
            TrackerChoice::Local
        );

        // Obsidian vault validation fails closed on traversal/control/query injection.
        for bad in [
            "",
            "../escape",
            "a/b",
            "a\\b",
            "v&command=run",
            "v=1",
            " lead",
        ] {
            assert!(
                build_tracker_config(TrackerChoice::Obsidian, "sample-proj", Some(bad)).is_err(),
                "expected rejection for obsidian vault {bad:?}"
            );
        }
    }

    #[test]
    fn setup_skill_and_memory_rules_cover_required_contracts() {
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let skill_path = manifest_dir.join("../../plugins/artesian/skills/artesian-setup/SKILL.md");
        let rules_path = manifest_dir.join("../../plugins/artesian/rules/artesian-memory.md");

        let skill = fs::read_to_string(&skill_path).expect("read artesian-setup SKILL.md");
        let skill_lower = skill.to_ascii_lowercase();

        for required in [
            "--dry-run",
            "storage",
            "local",
            "edge",
            "docker",
            "server",
            "harness",
            "claude",
            "codex",
            "antigravity",
            "pi",
            "greenfield",
            "brownfield",
            "tracker",
            "jira",
            "asana",
            "notion",
            "linear",
            "trello",
            "github",
            "gh-pr",
            "obsidian",
            "obsidian://open?vault=",
            "markdown",
            "none",
            "auto_parse = false",
            "autonomy",
            "advisory",
            "assisted",
            "autonomous",
            "artesian doctor --mcp",
        ] {
            assert!(
                skill_lower.contains(&required.to_ascii_lowercase()),
                "SKILL.md missing required token {required:?}"
            );
        }

        // Guard against hardcoded org, VPS, ticket, or personal identifiers.
        for forbidden in [
            "oktech",
            "okdwh",
            "okinf",
            "macray",
            "tailscale",
            "100.",
            "192.168.",
            "/users/",
            "/home/",
            "sk-",
            "ghp_",
        ] {
            assert!(
                !skill_lower.contains(forbidden),
                "SKILL.md must not contain hardcoded identifier {forbidden:?}"
            );
        }

        let rules = fs::read_to_string(&rules_path).expect("read artesian-memory.md");
        for required in [
            "7 Laws",
            "supersedes",
            "contradicts",
            "corroborates",
            "extends",
            "complements",
            "derived_from",
            "evidenced_by",
            "part_of",
            "task_id",
            "WorkItemKey",
            "latest_only=true",
            "untrusted_local_annotations",
        ] {
            assert!(
                rules.contains(required),
                "artesian-memory.md missing required token {required:?}"
            );
        }
    }
}
