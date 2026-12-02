// SPDX-License-Identifier: Apache-2.0

use std::fs;

use artesian_test_support::TempDir;

use super::*;
use crate::{MemoryId, OkfBackend};

fn fixture(name: &str) -> (TempDir, PublicationManifest) {
    let root = TempDir::new(name);
    let private = root.join("source");
    fs::create_dir(root.join("public")).unwrap();
    let records = [
        ("internal-guide-v1", "team"),
        ("internal-check-v1", "team"),
        ("unapproved-v1", "other-project"),
    ]
    .map(|(id, project)| {
        let mut record = MemoryRecord::new(
            MemoryId::new(id),
            id,
            "private source text and /private/host-path.md",
            vec!["private-tag".to_owned()],
            BTreeMap::new(),
            MemoryTier::L2Scenario,
        );
        record.project = Some(project.to_owned());
        record
    });
    let report = OkfBackend::new(&private)
        .write_records(&records, false)
        .unwrap();
    assert!(report.conflicts.is_empty());
    let concept = |id: &str, path: &str, title: &str| Approval {
        source_id: id.to_owned(),
        source_digest: source_digest(&private, "team", id).unwrap(),
        path: path.to_owned(),
        title: title.to_owned(),
        kind: "Runbook".to_owned(),
        body: "Reviewed public steps for checking a release.\n".to_owned(),
        sources: vec![Evidence {
            resource: "https://example.com/release-policy".to_owned(),
            title: Some("Published release policy".to_owned()),
        }],
        related: BTreeSet::new(),
    };
    let mut guide = concept("internal-guide-v1", "guide.md", "Release guide");
    guide.related.insert("ops/checklist.md".to_owned());
    let check = concept(
        "internal-check-v1",
        "ops/checklist.md",
        "Verify the release",
    );
    (
        root,
        PublicationManifest {
            project: "team".to_owned(),
            concepts: vec![guide, check],
            withdraw: BTreeSet::new(),
        },
    )
}

fn reconcile(
    root: &TempDir,
    manifest: &PublicationManifest,
    preview: bool,
) -> MemoryResult<PublicationReport> {
    publish(
        &root.join("source"),
        &root.join("public"),
        &root.join("private-state"),
        manifest,
        preview,
    )
}

#[test]
fn private_approval_publishes_only_public_fields_and_reconciles_withdrawal() {
    let (root, mut manifest) = fixture("okf-publication-reconciliation");
    let index = root.join("public/index.md");
    let human = "# Team handbook\n\nHuman introduction.\n";
    fs::write(&index, human).unwrap();
    fs::write(root.join("public/report.txt"), "report bytes").unwrap();
    let plan = reconcile(&root, &manifest, true).unwrap();
    assert!(plan.conflicts.is_empty());
    assert_eq!(
        plan.entries
            .iter()
            .filter(|entry| entry.action == "create")
            .count(),
        2
    );
    assert!(!root.join("private-state").exists());
    assert_eq!(fs::read_to_string(&index).unwrap(), human);
    assert!(!root.join("public/guide.md").exists());
    assert!(source_digest(&root.join("source"), "team", "unapproved-v1").is_err());

    let report = reconcile(&root, &manifest, false).unwrap();
    assert!(report.conflicts.is_empty());
    let guide_path = root.join("public/guide.md");
    let good = fs::read_to_string(&guide_path).unwrap();
    assert!(good.contains("type: Runbook") && good.contains("https://example.com/release-policy"));
    assert!(good.contains("[Verify the release](ops/checklist.md)"));
    for private in [
        "internal-guide-v1",
        "private source text",
        "private-tag",
        "/private/host-path.md",
        "artesian:",
        "verified:",
    ] {
        assert!(!good.contains(private), "unexpected field {private}");
    }
    let original_index = fs::read_to_string(&index).unwrap();
    assert!(original_index.starts_with(human));
    assert!(original_index.contains("[Release guide](guide.md)"));
    assert!(original_index.contains("[Verify the release](ops/checklist.md)"));
    let no_change = reconcile(&root, &manifest, false).unwrap();
    assert!(
        no_change
            .entries
            .iter()
            .all(|entry| entry.action == "unchanged")
    );

    fs::write(&guide_path, format!("{good}\nAn editor changed this.\n")).unwrap();
    let conflict = reconcile(&root, &manifest, false).unwrap();
    assert_eq!(conflict.conflicts, ["guide.md"]);
    assert!(
        fs::read_to_string(&guide_path)
            .unwrap()
            .ends_with("An editor changed this.\n")
    );
    fs::write(&guide_path, &good).unwrap();
    fs::write(&index, format!("{original_index}\nHuman footer.\n")).unwrap();

    manifest.concepts[0].title = "Revised release guide".to_owned();
    manifest.concepts.pop();
    manifest.concepts[0].related.clear();
    assert!(
        reconcile(&root, &manifest, true)
            .unwrap()
            .conflicts
            .contains(&"ops/checklist.md".to_owned())
    );
    manifest.withdraw.insert("ops/checklist.md".to_owned());
    manifest.concepts[0]
        .related
        .insert("ops/checklist.md".to_owned());
    let report = reconcile(&root, &manifest, false).unwrap();
    assert!(report.conflicts.is_empty());
    let guide = fs::read_to_string(&guide_path).unwrap();
    assert!(guide.contains("title: Revised release guide") && !guide.contains("ops/checklist.md"));
    assert!(!root.join("public/ops/checklist.md").exists());
    let index = fs::read_to_string(&index).unwrap();
    assert!(index.starts_with(human) && index.ends_with("Human footer.\n"));
    assert!(
        index.contains("[Revised release guide](guide.md)") && !index.contains("ops/checklist.md")
    );
    assert_eq!(
        fs::read_to_string(root.join("public/report.txt")).unwrap(),
        "report bytes"
    );
}

#[test]
fn revised_source_and_unapproved_links_fail_before_writing() {
    let (root, mut manifest) = fixture("okf-publication-invalid-approval");
    let digest = manifest.concepts[0].source_digest.clone();
    manifest.concepts[0].source_digest = "0".repeat(64);
    assert!(
        reconcile(&root, &manifest, false)
            .err()
            .unwrap()
            .to_string()
            .contains("source digest changed")
    );
    assert!(!root.join("private-state").exists());
    manifest.concepts[0].source_digest = digest;
    manifest.concepts[0].body = "[Private notes](file:///private/notes.md)".to_owned();
    assert!(reconcile(&root, &manifest, false).is_err());
    manifest.concepts[0].body = "<em>Reviewed note.</em>".to_owned();
    assert!(
        reconcile(&root, &manifest, false)
            .err()
            .unwrap()
            .to_string()
            .contains("raw HTML")
    );
    manifest.concepts[0].body = "Reviewed note.".to_owned();
    manifest.concepts[0].kind = "Attested Computation".to_owned();
    assert!(
        reconcile(&root, &manifest, false)
            .err()
            .unwrap()
            .to_string()
            .contains("computation metadata")
    );
    manifest.concepts[0].kind = "Runbook".to_owned();
    manifest.concepts[0].path = "index.md".to_owned();
    assert!(reconcile(&root, &manifest, false).is_err());
    assert!(!root.join("public/index.md").exists());
}

#[cfg(unix)]
#[test]
fn publication_rejects_a_symlink_as_the_private_state_directory() {
    use std::os::unix::fs::{PermissionsExt, symlink};

    let (root, manifest) = fixture("okf-publication-state-symlink");
    let public = root.join("public");
    fs::set_permissions(&public, fs::Permissions::from_mode(0o700)).unwrap();
    symlink(&public, root.join("private-state")).unwrap();
    assert!(reconcile(&root, &manifest, false).is_err());
    assert!(fs::read_dir(public).unwrap().next().is_none());
}

#[cfg(unix)]
#[test]
fn partially_written_publication_resumes_exact_manifest() {
    use std::os::unix::fs::PermissionsExt;

    let (root, mut manifest) = fixture("okf-publication-recovery");
    let ops = root.join("public/ops");
    fs::create_dir(&ops).unwrap();
    fs::set_permissions(&ops, fs::Permissions::from_mode(0o555)).unwrap();
    let first = reconcile(&root, &manifest, false);
    fs::set_permissions(&ops, fs::Permissions::from_mode(0o755)).unwrap();
    assert!(first.is_err());
    let guide = root.join("public/guide.md");
    assert!(guide.exists() && !root.join("public/index.md").exists());
    let pending = fs::read_to_string(root.join("private-state/publication.json")).unwrap();
    assert!(pending.contains("\"pending\":{") && !pending.contains("internal-check-v1"));

    let title = manifest.concepts[0].title.clone();
    manifest.concepts[0].title = "Different approval".to_owned();
    assert!(
        reconcile(&root, &manifest, false)
            .err()
            .unwrap()
            .to_string()
            .contains("same approved manifest")
    );
    manifest.concepts[0].title = title;
    let original = fs::read_to_string(&guide).unwrap();
    fs::write(&guide, "manual edit during recovery").unwrap();
    assert_eq!(
        reconcile(&root, &manifest, false).unwrap().conflicts,
        ["guide.md"]
    );
    fs::write(&guide, original).unwrap();
    assert!(
        reconcile(&root, &manifest, false)
            .unwrap()
            .conflicts
            .is_empty()
    );
    assert!(root.join("public/ops/checklist.md").exists());
    assert!(root.join("public/index.md").exists());
    assert!(
        fs::read_to_string(root.join("private-state/publication.json"))
            .unwrap()
            .ends_with("\"pending\":null}")
    );
}
