// SPDX-License-Identifier: Apache-2.0

use std::path::{Path, PathBuf};

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use tokio::fs;

use crate::{MemoryBackend, MemoryError, MemoryQuery, MemoryResult, SearchHit, SessionKey};

const ANCHOR_START: &str = "<!-- artesian:anchor -->";
const ANCHOR_END: &str = "<!-- /artesian:anchor -->";
const BLOCK_START: &str = "<!-- artesian:anchor -->\n```json\n";
const BLOCK_END: &str = "\n```\n<!-- /artesian:anchor -->";
pub(crate) const LEGACY_LOG_HEADER: &str =
    "---\ntype: log\ntitle: Artesian Memory Log\n---\n\n# Log\n";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionAnchor {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session: Option<SessionKey>,
    pub current_task: String,
    pub plan_pointer: Option<String>,
    pub last_decisions: Vec<String>,
    pub next_step: String,
    pub updated_at: DateTime<Utc>,
}

impl SessionAnchor {
    pub fn new(current_task: impl Into<String>, next_step: impl Into<String>) -> Self {
        Self {
            session: None,
            current_task: current_task.into(),
            plan_pointer: None,
            last_decisions: Vec::new(),
            next_step: next_step.into(),
            updated_at: Utc::now(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct AnchorAnchorStore {
    log_path: PathBuf,
    okf_root: Option<PathBuf>,
}

impl AnchorAnchorStore {
    pub fn new(root: impl AsRef<Path>) -> Self {
        let root = root.as_ref();
        let log_path = if root.join("log.md").exists() {
            root.join("log.md")
        } else {
            root.join("memory").join("log.md")
        };
        Self {
            log_path,
            okf_root: None,
        }
    }

    /// Keep Artesian runtime anchors outside the visible contents of a native OKF bundle.
    pub fn for_okf_bundle(root: impl AsRef<Path>) -> Self {
        let root = root.as_ref();
        Self {
            log_path: root.join(crate::okf::anchors::STATE_DIR),
            okf_root: Some(root.to_path_buf()),
        }
    }

    pub fn from_log_path(log_path: impl Into<PathBuf>) -> Self {
        Self {
            log_path: log_path.into(),
            okf_root: None,
        }
    }

    pub fn log_path(&self) -> &Path {
        &self.log_path
    }

    pub async fn set(&self, mut anchor: SessionAnchor) -> MemoryResult<SessionAnchor> {
        anchor.session = None;
        self.write(anchor).await
    }

    pub async fn set_for_session(
        &self,
        key: &SessionKey,
        mut anchor: SessionAnchor,
    ) -> MemoryResult<SessionAnchor> {
        anchor.session = (!key.is_default()).then(|| key.clone());
        self.write(anchor).await
    }

    async fn write(&self, mut anchor: SessionAnchor) -> MemoryResult<SessionAnchor> {
        if let Some(root) = self.okf_root.clone() {
            return tokio::task::spawn_blocking(move || crate::okf::anchors::write(&root, anchor))
                .await
                .map_err(|error| MemoryError::Backend(error.to_string()))?;
        }
        let directory = self
            .log_path
            .parent()
            .filter(|path| !path.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let lock = crate::SessionLaneLock::for_root(directory);
        let _guard = lock.acquire(&self.log_path.to_string_lossy(), None).await?;
        anchor.updated_at = Utc::now();
        let default_key = SessionKey::default_session();
        let key = anchor.session.as_ref().unwrap_or(&default_key);
        let rendered = render_anchor(&anchor)?;
        let out = if self.log_path.exists() {
            let existing = fs::read_to_string(&self.log_path).await?;
            if existing.starts_with(LEGACY_LOG_HEADER) {
                // Keep only the latest anchor per distinct SessionKey in Artesian-generated logs.
                let mut retained = parse_anchors(&existing)?;
                retained.retain(|item| !anchor_matches(item, key));
                retained.push(anchor.clone());
                let mut buf = String::from(LEGACY_LOG_HEADER);
                for item in &retained {
                    buf.push_str(&render_anchor(item)?);
                }
                buf
            } else {
                // Preserve human-authored markdown logs untouched (never add generated frontmatter).
                format!("{existing}{rendered}")
            }
        } else {
            format!("{LEGACY_LOG_HEADER}{rendered}")
        };
        if let Some(parent) = self.log_path.parent() {
            fs::create_dir_all(parent).await?;
        }
        let tmp_name = format!(
            ".{}.tmp-{}-{}",
            self.log_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("anchor"),
            std::process::id(),
            Utc::now().timestamp_nanos_opt().unwrap_or(0)
        );
        let tmp_path = self.log_path.with_file_name(tmp_name);
        fs::write(&tmp_path, out.as_bytes()).await?;
        if let Err(err) = fs::rename(&tmp_path, &self.log_path).await {
            let _ = fs::remove_file(&tmp_path).await;
            return Err(err.into());
        }
        Ok(anchor)
    }

    pub async fn get(&self) -> MemoryResult<Option<SessionAnchor>> {
        self.get_for_session(&SessionKey::default_session()).await
    }

    pub async fn get_for_session(&self, key: &SessionKey) -> MemoryResult<Option<SessionAnchor>> {
        if let Some(root) = self.okf_root.clone() {
            let key = key.clone();
            return tokio::task::spawn_blocking(move || crate::okf::anchors::read(&root, &key))
                .await
                .map_err(|error| MemoryError::Backend(error.to_string()))?;
        }
        if !self.log_path.exists() {
            return Ok(None);
        }
        let text = fs::read_to_string(&self.log_path).await?;
        latest_anchor_for(&text, key)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecoveryContext {
    pub anchor: SessionAnchor,
    pub hits: Vec<SearchHit>,
}

pub async fn recover_after_compaction(
    anchors: &AnchorAnchorStore,
    backend: &dyn MemoryBackend,
    limit: usize,
) -> MemoryResult<Option<RecoveryContext>> {
    let Some(anchor) = anchors.get().await? else {
        return Ok(None);
    };
    let query_text = format!("{} {}", anchor.current_task, anchor.next_step);
    let hits = backend
        .find(MemoryQuery::new(query_text).with_limit(limit))
        .await?;
    Ok(Some(RecoveryContext { anchor, hits }))
}

/// A storage key for one anchor within a boundary, session and branch.
pub fn scoped_anchor_key(
    scope: &crate::ResolvedScope,
    session_id: &str,
    branch: &str,
    agent_id: &str,
) -> MemoryResult<SessionKey> {
    let boundary = scope.boundary_id.as_ref().ok_or_else(|| {
        MemoryError::InvalidFile("a scoped anchor requires a complete boundary".into())
    })?;
    if [session_id, branch, agent_id]
        .into_iter()
        .any(|value| value.trim().is_empty())
    {
        return Err(MemoryError::InvalidFile(
            "a scoped anchor requires a session, branch and agent".into(),
        ));
    }
    Ok(SessionKey::new(
        Some(boundary.clone()),
        Some(session_id.into()),
        Some(serde_json::to_string(&(branch, agent_id))?),
    ))
}

/// Recover an exact anchor and only memories visible from the requested namespace.
pub async fn recover_scoped_anchor(
    anchors: &AnchorAnchorStore,
    backend: &dyn MemoryBackend,
    key: &SessionKey,
    scope: &crate::ResolvedScope,
    limit: usize,
    budget_tokens: usize,
) -> MemoryResult<Option<RecoveryContext>> {
    if scope.boundary_id.as_deref() != Some(key.user_id.as_str()) {
        return Err(MemoryError::InvalidFile(
            "anchor boundary does not match recall namespace".into(),
        ));
    }
    let Some(mut anchor) = anchors.get_for_session(key).await? else {
        return Ok(None);
    };
    let mut query = MemoryQuery::new(format!("{} {}", anchor.current_task, anchor.next_step))
        .with_project(&scope.namespace_path)
        .with_limit(limit);
    query.user_id = Some(scope.owner.clone());
    let mut hits = backend.find(query).await?;
    let cost = |text: &str| text.chars().count().div_ceil(4);
    let text_cost = |anchor: &SessionAnchor| {
        cost(&anchor.current_task)
            + cost(&anchor.next_step)
            + anchor
                .last_decisions
                .iter()
                .map(|text| cost(text))
                .sum::<usize>()
            + anchor.plan_pointer.as_deref().map_or(0, cost)
    };
    if text_cost(&anchor) > budget_tokens {
        anchor.last_decisions.clear();
        let pointer_cost = anchor.plan_pointer.as_deref().map_or(0, cost);
        let available = budget_tokens.saturating_sub(pointer_cost);
        if available >= 8 {
            let half = available / 2;
            anchor.current_task = anchor
                .current_task
                .chars()
                .take(half.saturating_mul(4))
                .collect();
            anchor.next_step = anchor
                .next_step
                .chars()
                .take((available - half).saturating_mul(4))
                .collect();
        } else {
            anchor.current_task.clear();
            anchor.next_step.clear();
            anchor.plan_pointer.get_or_insert_with(|| key.node_id());
        }
    }
    let Some(mut remaining) = budget_tokens.checked_sub(text_cost(&anchor)) else {
        return Ok(None);
    };
    hits.retain(|hit| {
        let Some(next) = remaining.checked_sub(cost(&hit.record.content)) else {
            return false;
        };
        remaining = next;
        true
    });
    Ok(Some(RecoveryContext { anchor, hits }))
}

fn latest_anchor_for(text: &str, key: &SessionKey) -> MemoryResult<Option<SessionAnchor>> {
    let anchors = parse_anchors(text)?;
    Ok(anchors
        .into_iter()
        .rev()
        .find(|anchor| anchor_matches(anchor, key)))
}

pub(crate) fn anchor_matches(anchor: &SessionAnchor, key: &SessionKey) -> bool {
    anchor
        .session
        .as_ref()
        .map_or_else(|| key.is_default(), |session| session == key)
}

pub(crate) fn render_anchor(anchor: &SessionAnchor) -> MemoryResult<String> {
    let payload = serde_json::to_string_pretty(anchor)?;
    Ok(format!("\n{BLOCK_START}{payload}{BLOCK_END}\n"))
}

pub(crate) fn parse_anchor_at_start(text: &str) -> MemoryResult<(SessionAnchor, &str)> {
    let (json, rest) = text
        .strip_prefix(BLOCK_START)
        .and_then(|block| block.split_once(BLOCK_END))
        .ok_or_else(|| MemoryError::InvalidFile("incomplete Artesian anchor block".to_string()))?;
    Ok((serde_json::from_str(json)?, rest))
}

/// Human OKF logs may mention the markers. Only complete blocks from the old writer are donors.
pub(crate) fn latest_attached_anchor(text: &str, key: &SessionKey) -> Option<SessionAnchor> {
    let text = normalize_lines(text);
    text.match_indices(BLOCK_START)
        .filter(|(offset, _)| at_line_start(&text, *offset))
        .filter_map(|(offset, _)| {
            let block = &text[offset..];
            let (anchor, unread) = parse_anchor_at_start(block).ok()?;
            if !anchor_matches(&anchor, key) {
                return None;
            }
            let generated = render_anchor(&anchor).ok()?;
            let consumed = &block[..block.len() - unread.len()];
            ((unread.is_empty() || unread.starts_with('\n'))
                && consumed == generated.trim_matches('\n'))
            .then_some(anchor)
        })
        .last()
}

fn normalize_lines(text: &str) -> std::borrow::Cow<'_, str> {
    if text.contains("\r\n") {
        std::borrow::Cow::Owned(text.replace("\r\n", "\n"))
    } else {
        std::borrow::Cow::Borrowed(text)
    }
}

fn at_line_start(text: &str, offset: usize) -> bool {
    offset == 0 || text.as_bytes()[offset - 1] == b'\n'
}

fn parse_anchors(text: &str) -> MemoryResult<Vec<SessionAnchor>> {
    let mut anchors = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find(ANCHOR_START) {
        let after_start = &rest[start + ANCHOR_START.len()..];
        let Some(end) = after_start.find(ANCHOR_END) else {
            return Err(MemoryError::InvalidFile(
                "unterminated Anchor anchor".to_string(),
            ));
        };
        let block = &after_start[..end];
        anchors.push(parse_anchor_block(block)?);
        rest = &after_start[end + ANCHOR_END.len()..];
    }
    Ok(anchors)
}

fn parse_anchor_block(block: &str) -> MemoryResult<SessionAnchor> {
    let json = block
        .split_once("```json")
        .and_then(|(_, rest)| rest.split_once("```").map(|(json, _)| json.trim()))
        .ok_or_else(|| MemoryError::InvalidFile("missing Anchor anchor JSON".to_string()))?;
    Ok(serde_json::from_str(json)?)
}
