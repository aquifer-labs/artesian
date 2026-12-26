// SPDX-License-Identifier: Apache-2.0

use artesian_core::ArtesianConfig;

#[test]
fn top_level_projects_tracker_does_not_collide_with_memory_projects_isolation() {
    let toml = r#"
mode = "memory"
agents = []

[memory]
backend = "files"
root = ".artesian"
collection = "main"

[memory.projects.oktech]
require_user_id = true
require_tags_prefix = ["team:"]

[projects.oktech.tracker]
provider = "jira"
key_patterns = ['^OKDWH-\d+$', '^OKINF-\d+$']
base_url = "https://jira.oktech.example/browse/"
fallback = "headrace_markdown"
auto_parse = true

[projects.bot_team.tracker]
provider = "notion"
key_patterns = ['^BOT-\d+$', '^GRO-\d+$']
base_url = "https://www.notion.so/bot-team/"
url_template = "{base_url}?pvs=4&q={key}"

[projects.artesian.tracker]
provider = "gh"
key_patterns = ['^aquifer-labs/artesian#\d+$']
base_url = "https://github.com/"
url_template = "{base_url}{owner}/{repo}/issues/{number}"
pr_url_template = "{base_url}{owner}/{repo}/pull/{number}"

[projects.solo_vault.tracker]
provider = "local"
key_patterns = ['^T-\d+$']
obsidian_base_url = "obsidian://open?vault=notes&file="
local_tasks_root = "./.artesian"
"#;

    let cfg = ArtesianConfig::from_toml_validated(toml).expect("valid config");
    assert!(cfg.memory.projects.get("oktech").unwrap().require_user_id);
    assert_eq!(
        cfg.projects
            .get("oktech")
            .unwrap()
            .tracker
            .as_ref()
            .unwrap()
            .provider,
        "jira"
    );
    assert_eq!(
        cfg.projects
            .get("solo_vault")
            .unwrap()
            .tracker
            .as_ref()
            .unwrap()
            .provider,
        "local"
    );

    let encoded = cfg.to_toml().unwrap();
    let decoded = ArtesianConfig::from_toml_validated(&encoded).unwrap();
    assert_eq!(decoded, cfg);
}

#[test]
fn rejects_invalid_regex_and_overlapping_patterns() {
    let invalid_regex = r#"
mode = "memory"
agents = []
[memory]
backend = "files"
root = ".artesian"
[projects.bad.tracker]
provider = "jira"
key_patterns = ['^[unclosed']
"#;
    assert!(ArtesianConfig::from_toml_validated(invalid_regex).is_err());

    let overlap_same = r#"
mode = "memory"
agents = []
[memory]
backend = "files"
root = ".artesian"
[projects.bad.tracker]
provider = "jira"
key_patterns = ['^OKDWH-\d+$', '^OK[A-Z]+-\d+$']
"#;
    let err = ArtesianConfig::from_toml_validated(overlap_same).unwrap_err();
    assert!(err.contains("overlapping"), "{err}");

    let overlap_secondary = r#"
mode = "memory"
agents = []
[memory]
backend = "files"
root = ".artesian"
[projects.bad.tracker]
provider = "notion"
key_patterns = ['^BOT-\d+$']
[[projects.bad.tracker.secondary_trackers]]
provider = "linear"
key_patterns = ['^(BOT|GRO)-\d+$']
"#;
    let err = ArtesianConfig::from_toml_validated(overlap_secondary).unwrap_err();
    assert!(err.contains("overlapping"), "{err}");
}

#[test]
fn validates_tracker_urls_and_loopback_http_gate() {
    for bad_base in [
        "javascript:alert(1)",
        "file:///etc/passwd",
        "https://user:pass@jira.example/browse/",
        "https://jira.example/browse/%2e%2e/admin",
        "http://jira.example/browse/",
        "http://127.0.0.1:8080/browse/",
    ] {
        let toml = format!(
            "mode = \"memory\"\nagents = []\n[memory]\nbackend = \"files\"\nroot = \".artesian\"\n[projects.p.tracker]\nprovider = \"jira\"\nbase_url = \"{bad_base}\"\n"
        );
        assert!(
            ArtesianConfig::from_toml_validated(&toml).is_err(),
            "expected rejection for base_url={bad_base}"
        );
    }

    // Loopback HTTP allowed strictly when allow_loopback_http = true.
    let loopback_ok = r#"
mode = "memory"
agents = []
[memory]
backend = "files"
root = ".artesian"
[projects.dev.tracker]
provider = "jira"
base_url = "http://127.0.0.1:8080/browse/"
allow_loopback_http = true
"#;
    assert!(ArtesianConfig::from_toml_validated(loopback_ok).is_ok());

    // Wrong host in url_template rejected.
    let wrong_host_tmpl = r#"
mode = "memory"
agents = []
[memory]
backend = "files"
root = ".artesian"
[projects.p.tracker]
provider = "jira"
base_url = "https://jira.example/browse/"
url_template = "https://evil.example/{key}"
"#;
    assert!(ArtesianConfig::from_toml_validated(wrong_host_tmpl).is_err());

    // obsidian://advanced-uri rejected; obsidian://open allowed.
    let bad_obs = r#"
mode = "memory"
agents = []
[memory]
backend = "files"
root = ".artesian"
[projects.p.tracker]
provider = "local"
obsidian_base_url = "obsidian://advanced-uri?vault=notes&eval=1"
"#;
    assert!(ArtesianConfig::from_toml_validated(bad_obs).is_err());

    let bad_obs_param = r#"
mode = "memory"
agents = []
[memory]
backend = "files"
root = ".artesian"
[projects.p.tracker]
provider = "local"
obsidian_base_url = "obsidian://open?vault=notes&file=a&command=run"
"#;
    assert!(ArtesianConfig::from_toml_validated(bad_obs_param).is_err());
}
