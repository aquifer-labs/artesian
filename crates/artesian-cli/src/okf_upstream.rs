// SPDX-License-Identifier: Apache-2.0

//! Offline verification of the pinned OKF specification lockfile against a
//! candidate specification document.
//!
//! Pre-1.0 OKF versions may introduce breaking changes in any revision, so there
//! is intentionally no `compatible_patch` auto-accept classification. Every
//! difference requires manual review.

use std::{fs, path::PathBuf};

use anyhow::{Context, Result, ensure};
use clap::Args as ClapArgs;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

const DEFAULT_LOCKFILE: &str = "crates/aquifer/okf-upstream.lock.toml";

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub(super) struct UpstreamLockfile {
    pub(super) spec: SpecPin,
    pub(super) knowledge_compiler_ref: KnowledgeCompilerPin,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub(super) struct SpecPin {
    pub(super) repo: String,
    pub(super) version: String,
    pub(super) commit: String,
    pub(super) spec_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub(super) struct KnowledgeCompilerPin {
    pub(super) repo: String,
    pub(super) version: String,
    pub(super) commit: String,
}

/// Drift classification. Intentionally omits any `compatible_patch` variant:
/// pre-1.0 specification updates may contain breaking changes regardless of version bump.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum UpstreamStatus {
    Unchanged,
    SameVersionContentDrift,
    VersionChangeReviewRequired,
    CommitDriftReviewRequired,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(super) struct UpstreamCheckReport {
    pub(super) status: UpstreamStatus,
    pub(super) review_required: bool,
    pub(super) lockfile: String,
    pub(super) pinned_version: String,
    pub(super) pinned_commit: String,
    pub(super) pinned_spec_sha256: String,
    pub(super) candidate_version: Option<String>,
    pub(super) candidate_commit: Option<String>,
    pub(super) candidate_spec_sha256: String,
    pub(super) message: String,
}

#[derive(Debug, ClapArgs)]
pub(super) struct Args {
    /// Path to the OKF upstream lockfile TOML.
    #[arg(long, default_value = DEFAULT_LOCKFILE)]
    lockfile: PathBuf,
    /// Offline path to the candidate OKF specification file to hash with SHA-256.
    #[arg(long)]
    candidate_spec: PathBuf,
    /// Optional version label reported by the candidate specification.
    #[arg(long)]
    candidate_version: Option<String>,
    /// Optional immutable 40-character commit SHA of the candidate specification.
    #[arg(long)]
    candidate_commit: Option<String>,
    /// Exit non-zero if any drift or version/commit change is detected.
    #[arg(long)]
    fail_on_drift: bool,
}

fn is_hex_len(value: &str, expected: usize) -> bool {
    value.len() == expected && value.bytes().all(|b| b.is_ascii_hexdigit())
}

fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

pub(super) fn parse_lockfile(toml_text: &str) -> Result<UpstreamLockfile> {
    let lock: UpstreamLockfile =
        toml::from_str(toml_text).context("invalid OKF upstream lockfile TOML")?;
    ensure!(
        !lock.spec.repo.trim().is_empty()
            && !lock.spec.version.trim().is_empty()
            && is_hex_len(&lock.spec.commit, 40)
            && is_hex_len(&lock.spec.spec_sha256, 64),
        "invalid spec pin in OKF upstream lockfile"
    );
    ensure!(
        !lock.knowledge_compiler_ref.repo.trim().is_empty()
            && !lock.knowledge_compiler_ref.version.trim().is_empty()
            && is_hex_len(&lock.knowledge_compiler_ref.commit, 40),
        "invalid knowledge_compiler_ref pin in OKF upstream lockfile"
    );
    Ok(lock)
}

pub(super) fn check_candidate(
    lockfile_label: &str,
    lock: &UpstreamLockfile,
    candidate_bytes: &[u8],
    candidate_version: Option<&str>,
    candidate_commit: Option<&str>,
) -> Result<UpstreamCheckReport> {
    if let Some(commit) = candidate_commit {
        ensure!(
            is_hex_len(commit, 40),
            "candidate commit must be a 40-character hexadecimal SHA"
        );
    }
    let candidate_sha = sha256_hex(candidate_bytes);
    let pinned_sha = lock.spec.spec_sha256.to_ascii_lowercase();
    let version_changed = candidate_version
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .is_some_and(|v| v != lock.spec.version);
    let commit_changed = candidate_commit
        .map(|c| c.to_ascii_lowercase())
        .is_some_and(|c| c != lock.spec.commit.to_ascii_lowercase());
    let digest_changed = candidate_sha != pinned_sha;

    let (status, message) = if version_changed {
        (
            UpstreamStatus::VersionChangeReviewRequired,
            format!(
                "OKF spec version changed from {} to {}; manual review required (pre-1.0 revisions may be breaking)",
                lock.spec.version,
                candidate_version.unwrap_or_default().trim()
            ),
        )
    } else if digest_changed {
        (
            UpstreamStatus::SameVersionContentDrift,
            format!(
                "OKF spec {} content drifted (pinned sha256 {}, candidate {}); manual review required",
                lock.spec.version, pinned_sha, candidate_sha
            ),
        )
    } else if commit_changed {
        (
            UpstreamStatus::CommitDriftReviewRequired,
            format!(
                "OKF spec commit changed from {} to {} with identical SHA-256; manual review required",
                lock.spec.commit,
                candidate_commit.unwrap_or_default()
            ),
        )
    } else {
        (
            UpstreamStatus::Unchanged,
            format!(
                "OKF spec {} matches pinned SHA-256 {}",
                lock.spec.version, pinned_sha
            ),
        )
    };

    Ok(UpstreamCheckReport {
        status,
        review_required: status != UpstreamStatus::Unchanged,
        lockfile: lockfile_label.to_owned(),
        pinned_version: lock.spec.version.clone(),
        pinned_commit: lock.spec.commit.clone(),
        pinned_spec_sha256: pinned_sha,
        candidate_version: candidate_version.map(|v| v.trim().to_owned()),
        candidate_commit: candidate_commit.map(|c| c.to_ascii_lowercase()),
        candidate_spec_sha256: candidate_sha,
        message,
    })
}

pub(super) fn run(args: Args) -> Result<()> {
    let lock_text = fs::read_to_string(&args.lockfile)
        .with_context(|| format!("read OKF upstream lockfile {}", args.lockfile.display()))?;
    let lock = parse_lockfile(&lock_text)?;
    let candidate_bytes = fs::read(&args.candidate_spec)
        .with_context(|| format!("read candidate OKF spec {}", args.candidate_spec.display()))?;
    let report = check_candidate(
        &args.lockfile.display().to_string(),
        &lock,
        &candidate_bytes,
        args.candidate_version.as_deref(),
        args.candidate_commit.as_deref(),
    )?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    if args.fail_on_drift && report.review_required {
        anyhow::bail!("{}", report.message);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checked_in_lockfile_matches_exact_pins() {
        let lock = parse_lockfile(include_str!("../../aquifer/okf-upstream.lock.toml")).unwrap();
        assert_eq!(
            lock.spec.repo,
            "https://github.com/open-knowledge-format/open-knowledge-format"
        );
        assert_eq!(lock.spec.version, "0.3");
        assert_eq!(lock.spec.commit, "527e81aff55992be21507e97004286789126f88c");
        assert_eq!(
            lock.spec.spec_sha256,
            "a1fcc51be23fce5c1e4e198f0a71af6046a5286503959caa4009311f74fac3f1"
        );
        assert_eq!(
            lock.knowledge_compiler_ref.repo,
            "https://github.com/GoogleCloudPlatform/knowledge-compiler"
        );
        assert_eq!(lock.knowledge_compiler_ref.version, "1.4.6");
        assert_eq!(
            lock.knowledge_compiler_ref.commit,
            "a7b246202aee57cfbda1174646aff7ea5ee2b3ca"
        );
    }

    #[test]
    fn detects_same_version_sha256_drift_without_compatible_patch() {
        let original = b"# OKF 0.3\n";
        let lock = UpstreamLockfile {
            spec: SpecPin {
                repo: "https://github.com/open-knowledge-format/open-knowledge-format".into(),
                version: "0.3".into(),
                commit: "527e81aff55992be21507e97004286789126f88c".into(),
                spec_sha256: sha256_hex(original),
            },
            knowledge_compiler_ref: KnowledgeCompilerPin {
                repo: "https://github.com/GoogleCloudPlatform/knowledge-compiler".into(),
                version: "1.4.6".into(),
                commit: "a7b246202aee57cfbda1174646aff7ea5ee2b3ca".into(),
            },
        };

        let ok = check_candidate(
            "lock.toml",
            &lock,
            original,
            Some("0.3"),
            Some("527e81aff55992be21507e97004286789126f88c"),
        )
        .unwrap();
        assert_eq!(ok.status, UpstreamStatus::Unchanged);
        assert!(!ok.review_required);

        // Same version string, modified bytes => content drift.
        let drifted = check_candidate(
            "lock.toml",
            &lock,
            b"# OKF 0.3 (silently changed)\n",
            Some("0.3"),
            Some("527e81aff55992be21507e97004286789126f88c"),
        )
        .unwrap();
        assert_eq!(drifted.status, UpstreamStatus::SameVersionContentDrift);
        assert!(drifted.review_required);
        let drifted_json = serde_json::to_string(&drifted).unwrap();
        assert!(!drifted_json.contains("compatible_patch"));

        // Any version change (even patch-like 0.3.1 or minor 0.4) requires manual review.
        for candidate in ["0.3.1", "0.4", "1.0"] {
            let changed = check_candidate(
                "lock.toml",
                &lock,
                b"# OKF updated\n",
                Some(candidate),
                None,
            )
            .unwrap();
            assert_eq!(changed.status, UpstreamStatus::VersionChangeReviewRequired);
            assert!(changed.review_required);
            assert!(
                !serde_json::to_string(&changed)
                    .unwrap()
                    .contains("compatible_patch")
            );
        }

        // Identical bytes at a different commit still flags review.
        let commit_moved = check_candidate(
            "lock.toml",
            &lock,
            original,
            Some("0.3"),
            Some("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"),
        )
        .unwrap();
        assert_eq!(
            commit_moved.status,
            UpstreamStatus::CommitDriftReviewRequired
        );
        assert!(commit_moved.review_required);
    }
}
