// SPDX-License-Identifier: Apache-2.0

use std::{
    fs,
    io::{BufRead, BufReader},
    path::{Component, Path},
};

use serde::Deserialize;
use sha2::{Digest, Sha256};

#[derive(Deserialize)]
struct RepoEvidence {
    path: String,
    line_range: [usize; 2],
    digest: String,
}

/// Check a repo evidence reference against the exact lines, preserving their bytes.
/// Other evidence URI schemes are handled by their respective providers.
pub fn evidence_is_current(root: Option<&Path>, evidence_ref: Option<&str>) -> bool {
    let Some(value) = evidence_ref.and_then(|value| {
        value
            .strip_prefix("repo:")
            .or_else(|| value.starts_with('{').then_some(value))
    }) else {
        return true;
    };
    let Ok(reference) = serde_json::from_str::<RepoEvidence>(value) else {
        return false;
    };
    let Some(root) = root else {
        return false;
    };
    let relative = Path::new(&reference.path);
    let [first, last] = reference.line_range;
    if first == 0 || last < first || reference.digest.len() != 64 || relative.as_os_str().is_empty()
    {
        return false;
    }
    let mut path = root.to_path_buf();
    for component in relative.components() {
        let Component::Normal(segment) = component else {
            return false;
        };
        path.push(segment);
        if !fs::symlink_metadata(&path).is_ok_and(|metadata| !metadata.file_type().is_symlink()) {
            return false;
        }
    }
    let Ok(metadata) = path.metadata() else {
        return false;
    };
    if !metadata.is_file() || metadata.len() > 8 * 1024 * 1024 {
        return false;
    }
    let Ok(file) = fs::File::open(&path) else {
        return false;
    };
    let mut reader = BufReader::new(file);
    let mut bytes = Vec::new();
    let mut hash = Sha256::new();
    for line in 1..=last {
        bytes.clear();
        if reader
            .read_until(b'\n', &mut bytes)
            .ok()
            .is_none_or(|read| read == 0)
        {
            return false;
        }
        if line >= first {
            hash.update(&bytes);
        }
    }
    format!("{:x}", hash.finalize()).eq_ignore_ascii_case(&reference.digest)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checks_exact_source_lines_and_fails_closed_on_changes() {
        let dir = artesian_test_support::TempDir::new("evidence-current");
        let path = dir.path().join("notes.md");
        fs::write(&path, "heading\nsource\nend\n").unwrap();
        let digest = format!("{:x}", Sha256::digest(b"source\n"));
        let evidence =
            serde_json::json!({ "path": "notes.md", "line_range": [2, 2], "digest": digest })
                .to_string();
        assert!(evidence_is_current(Some(dir.path()), Some(&evidence)));
        fs::write(path, "heading\nother\nend\n").unwrap();
        assert!(!evidence_is_current(Some(dir.path()), Some(&evidence)));
    }
}
