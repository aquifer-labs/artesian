// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Component, Path, PathBuf},
    process::Command,
};

use anyhow::{Context, Result, ensure};
use pulldown_cmark::{Event, Options, Parser, Tag};
use serde_yaml::Value;

use crate::okf::{Direction, ExchangeArgs};

const COMPILER_VERSION: &str = "1.4.6";
const COMPILER_REVISION: &str = "a7b246202aee57cfbda1174646aff7ea5ee2b3ca";
const MAX_CONCEPT_BYTES: u64 = 8 * 1024 * 1024;

#[derive(Debug, clap::Args)]
pub(super) struct Args {
    /// Root of the source Knowledge Compiler vault.
    vault: PathBuf,
    /// Local Knowledge Compiler checkout containing the pinned revision.
    #[arg(long)]
    compiler: PathBuf,
    /// Exact, reviewed Markdown file under wiki/. Repeat for every approved concept.
    #[arg(long = "concept", required = true)]
    concepts: Vec<PathBuf>,
    #[arg(long, default_value = crate::DEFAULT_CONFIG)]
    config: PathBuf,
    #[arg(long)]
    project: Option<String>,
    /// Run validation and import preview only.
    #[arg(long)]
    dry_run: bool,
}

pub(super) async fn run(args: Args) -> Result<()> {
    let temporary = tempfile::tempdir()?;
    let bundle = temporary.path().join("vault");
    project(&args.vault, &bundle, &args.concepts)?;
    let scripts = temporary.path().join("scripts");
    fs::create_dir(&scripts)?;
    for script in ["vault_lint.py", "okf.py"] {
        let git = Command::new("git")
            .env("GIT_NO_REPLACE_OBJECTS", "1")
            .arg("-C")
            .arg(&args.compiler)
            .args(["show", &format!("{COMPILER_REVISION}:scripts/{script}")])
            .output()
            .context("read pinned Knowledge Compiler source")?;
        ensure!(
            git.status.success(),
            "Knowledge Compiler checkout must contain v{COMPILER_VERSION} ({COMPILER_REVISION})"
        );
        fs::write(scripts.join(script), git.stdout)?;
    }
    let lint = Command::new("python3")
        .arg("-I").arg("-B").arg("-c")
        .arg("import runpy,sys; script=sys.argv.pop(1); sys.path.insert(0,sys.argv.pop(1)); runpy.run_path(script,run_name='__main__')")
        .arg(scripts.join("vault_lint.py")).arg(&scripts)
        .arg(&bundle).args(["--strict", "--json"])
        .output().context("run the pinned Knowledge Compiler vault lint")?;
    let report: serde_json::Value =
        serde_json::from_slice(&lint.stdout).context("pinned vault lint did not return JSON")?;
    ensure!(
        lint.status.success()
            && report["strict_passed"] == true
            && report["bundle_okf_version"] == "0.3"
            && report["trust_tier_counts"]["human-reviewed"].as_u64()
                == Some(args.concepts.len() as u64),
        "pinned vault lint rejected the projected OKF 0.3 bundle: {report}"
    );

    for dry_run in [true, false]
        .into_iter()
        .filter(|preview| *preview || !args.dry_run)
    {
        crate::okf::exchange(
            ExchangeArgs {
                bundle: bundle.clone(),
                config: args.config.clone(),
                project: args.project.clone(),
                all_projects: false,
                dry_run,
            },
            Direction::Import {
                new_revisions: Vec::new(),
            },
        )
        .await?;
    }
    Ok(())
}

fn project(vault: &Path, bundle: &Path, approved: &[PathBuf]) -> Result<()> {
    let vault = vault.canonicalize().context("open source vault")?;
    let mut concepts = BTreeSet::new();
    let mut indexes = BTreeMap::<PathBuf, Vec<PathBuf>>::new();
    for relative in approved {
        ensure!(concepts.insert(relative), "duplicate approved concept path");
        let text = read_approved(&vault, relative)?;
        let output =
            concept(&text, relative).with_context(|| format!("project {}", relative.display()))?;
        let path = bundle.join(relative);
        fs::create_dir_all(path.parent().context("missing concept parent")?)?;
        fs::write(&path, output)?;
        for dir in relative.ancestors().skip(1) {
            indexes
                .entry(dir.to_owned())
                .or_default()
                .push(relative.clone());
        }
    }
    for (dir, paths) in indexes {
        let mut index = if dir.as_os_str().is_empty() {
            "---\nokf_version: '0.3'\n---\n\n# Knowledge index\n".to_owned()
        } else {
            "# Concepts\n".to_owned()
        };
        for path in paths {
            let path = path
                .strip_prefix(&dir)?
                .to_str()
                .context("non-Unicode concept path")?;
            index.push_str(&format!("\n- [Concept](<{path}>)"));
        }
        fs::write(bundle.join(dir).join("index.md"), index)?;
    }
    Ok(())
}

fn read_approved(vault: &Path, relative: &Path) -> Result<String> {
    ensure!(
        relative.starts_with("wiki")
            && relative.extension().is_some_and(|ext| ext == "md")
            && relative.components().count() > 1,
        "concept must be a Markdown file under wiki/"
    );
    let mut source = vault.to_owned();
    for segment in relative.components() {
        let Component::Normal(segment) = segment else {
            anyhow::bail!("invalid concept path");
        };
        let name = segment.to_str().context("non-Unicode concept path")?;
        ensure!(
            name.chars()
                .all(|c| c.is_alphanumeric() || matches!(c, '_' | '-' | '.' | ' '))
                && !name.starts_with('.')
                && !matches!(
                    name.to_ascii_lowercase().as_str(),
                    "raw" | "cache" | "caches" | "hooks" | "index.md" | "log.md" | "__pycache__"
                ),
            "excluded concept path"
        );
        source.push(segment);
        ensure!(
            !fs::symlink_metadata(&source)?.file_type().is_symlink(),
            "symlink in concept path"
        );
    }
    let metadata = fs::metadata(&source)?;
    ensure!(
        metadata.is_file() && metadata.len() <= MAX_CONCEPT_BYTES,
        "invalid concept file"
    );
    Ok(fs::read_to_string(source)?)
}

fn concept(text: &str, path: &Path) -> Result<String> {
    let text = text.replace("\r\n", "\n");
    let (front, body) = text
        .strip_prefix("---\n")
        .and_then(|text| text.split_once("\n---\n"))
        .context("concept requires OKF frontmatter")?;
    ensure!(
        front.len() <= 16 * 1024,
        "concept frontmatter exceeds 16 KiB"
    );
    let mut fields: serde_yaml::Mapping = serde_yaml::from_str(front)?;
    ensure!(
        !fields.contains_key("x-artesian-record"),
        "external Artesian record extension"
    );
    ensure!(
        fields
            .get("type")
            .and_then(Value::as_str)
            .is_some_and(|value| !value.trim().is_empty()),
        "concept requires a type"
    );
    ensure!(
        fields
            .get("verified")
            .and_then(Value::as_sequence)
            .is_some_and(|events| events.iter().any(|event| {
                event
                    .get("by")
                    .and_then(Value::as_str)
                    .and_then(|actor| actor.strip_prefix("human:"))
                    .is_some_and(|actor| !actor.trim().is_empty())
            })),
        "concept requires a human review"
    );
    if let Some(sources) = fields.get_mut("sources").and_then(Value::as_sequence_mut) {
        for entry in sources {
            if let Some(resource) = entry.get_mut("resource")
                && let Some(pointer) = resource
                    .as_str()
                    .and_then(|resource| evidence_uri(path, resource))
            {
                *resource = Value::String(pointer);
            }
        }
    }
    let mut edits = Vec::new();
    for (event, range) in Parser::new_ext(body, Options::all()).into_offset_iter() {
        if let Event::Start(Tag::Link { dest_url, .. } | Tag::Image { dest_url, .. }) = event
            && let Some(pointer) = evidence_uri(path, &dest_url)
        {
            let link = &body[range.clone()];
            let offset = link
                .rfind(dest_url.as_ref())
                .context("use an inline Markdown link for raw evidence")?;
            edits.push((
                range.start + offset,
                range.start + offset + dest_url.len(),
                pointer,
            ));
        }
    }
    let mut body = body.to_owned();
    for (start, end, pointer) in edits.into_iter().rev() {
        body.replace_range(start..end, &pointer);
    }
    Ok(format!(
        "---\n{}---\n{body}",
        serde_yaml::to_string(&fields)?
    ))
}

fn evidence_uri(concept: &Path, link: &str) -> Option<String> {
    if link.contains(':') || link.starts_with("//") {
        return None;
    }
    let (path, fragment) = link.split_once('#').unwrap_or((link, ""));
    let mut segments: Vec<_> = if path.starts_with('/') {
        Vec::new()
    } else {
        concept.parent()?.to_str()?.split('/').collect()
    };
    for part in path.split('/') {
        match part {
            "" | "." => {}
            ".." => {
                segments.pop()?;
            }
            _ => segments.push(part),
        }
    }
    if segments.first() != Some(&"raw") || segments.len() < 2 {
        return None;
    }
    let fragment = if fragment.is_empty() {
        String::new()
    } else {
        format!("#{fragment}")
    };
    Some(format!("evidence:{}{fragment}", segments.join("/")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projection_rewrites_raw_links_and_rejects_record_spoofing() {
        let path = Path::new("wiki/team/fact.md");
        let reviewed = "---\ntype: Concept\nverified: [{by: 'human:reviewer', at: '2026-01-01'}]\n---\n[Source](../../raw/input.md#L1-L5)";
        assert!(
            concept(reviewed, path)
                .unwrap()
                .contains("[Source](evidence:raw/input.md#L1-L5)")
        );
        assert!(
            concept(
                &reviewed.replace("type: Concept", "type: Concept\nx-artesian-record: {}"),
                path
            )
            .is_err()
        );
    }

    #[cfg(unix)]
    #[test]
    fn projection_rejects_symlinks_and_raw_paths() {
        let vault = tempfile::tempdir().unwrap();
        fs::create_dir(vault.path().join("wiki")).unwrap();
        fs::write(vault.path().join("excluded.md"), "private").unwrap();
        std::os::unix::fs::symlink("../excluded.md", vault.path().join("wiki/approved.md"))
            .unwrap();
        assert!(read_approved(vault.path(), Path::new("wiki/approved.md")).is_err());
        assert!(read_approved(vault.path(), Path::new("wiki/raw/approved.md")).is_err());
    }

    #[test]
    fn compiler_pin_matches_upstream_lockfile() {
        let lock: toml::Value =
            toml::from_str(include_str!("../../aquifer/okf-upstream.lock.toml"))
                .expect("valid okf-upstream.lock.toml");
        let kc = lock["knowledge_compiler_ref"]
            .as_table()
            .expect("knowledge_compiler_ref table");
        assert_eq!(kc["version"].as_str(), Some(COMPILER_VERSION));
        assert_eq!(kc["commit"].as_str(), Some(COMPILER_REVISION));
    }
}
