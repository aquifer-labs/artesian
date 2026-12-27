// SPDX-License-Identifier: Apache-2.0

//! Race-free cross-process lane locks backed by persistent OS advisory locks (`fs2`).

#![forbid(unsafe_code)]

use std::{
    env,
    ffi::OsString,
    fs::{self, File, OpenOptions},
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use fs2::FileExt;
use tokio::time;

use crate::{MemoryError, MemoryResult};

const DEFAULT_TIMEOUT: Duration = Duration::from_secs(5);
const POLL_INTERVAL: Duration = Duration::from_millis(25);

#[derive(Debug, Clone)]
pub struct SessionLaneLock {
    root: PathBuf,
    anchor: Option<PathBuf>,
    timeout: Duration,
}

impl PartialEq for SessionLaneLock {
    fn eq(&self, other: &Self) -> bool {
        self.root == other.root && self.timeout == other.timeout
    }
}

impl Eq for SessionLaneLock {}

impl SessionLaneLock {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            anchor: None,
            timeout: DEFAULT_TIMEOUT,
        }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn for_root(root: impl AsRef<Path>) -> Self {
        let anchor = root.as_ref();
        let lock_dir = resolve_lock_dir(Some(anchor));
        let anchor = if lock_dir.starts_with(anchor) && !anchor.as_os_str().is_empty() {
            Some(anchor.to_path_buf())
        } else {
            None
        };
        Self {
            root: lock_dir,
            anchor,
            timeout: DEFAULT_TIMEOUT,
        }
    }

    pub fn default_rooted() -> Self {
        Self::new(resolve_lock_dir(None))
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Attempt to acquire `lane` immediately without waiting.
    ///
    /// Lock files are persistent and never unlinked on release so concurrent contenders always
    /// contend on the exact same inode via the OS kernel advisory lock (`fs2::FileExt`).
    pub fn try_acquire_lane(&self, lane: &str) -> MemoryResult<Option<SessionLaneGuard>> {
        let lane = sanitize_lane_part(lane);
        ensure_lock_dir_no_symlink(self.anchor.as_deref(), &self.root)?;
        let path = self.root.join(format!("{lane}.lock"));
        verify_not_symlink(&path)?;
        try_lock_file(&path)
    }

    pub async fn acquire(
        &self,
        collection: &str,
        session_id: Option<&str>,
    ) -> MemoryResult<SessionLaneGuard> {
        let lane = lane_name(collection, session_id);
        ensure_lock_dir_no_symlink(self.anchor.as_deref(), &self.root)?;
        let path = self.root.join(format!("{lane}.lock"));
        verify_not_symlink(&path)?;
        let started = Instant::now();
        loop {
            verify_not_symlink(&path)?;
            if let Some(guard) = try_lock_file(&path)? {
                return Ok(guard);
            }
            if started.elapsed() >= self.timeout {
                return Err(MemoryError::LaneLockTimeout {
                    lane,
                    timeout_millis: self.timeout.as_millis(),
                });
            }
            time::sleep(POLL_INTERVAL).await;
        }
    }
}

fn verify_not_symlink(path: &Path) -> MemoryResult<()> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => Err(MemoryError::InvalidFile(format!(
            "refusing symlinked lane lock path: {}",
            path.display()
        ))),
        Ok(_) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.into()),
    }
}

fn ensure_lock_dir_no_symlink(anchor: Option<&Path>, dir: &Path) -> MemoryResult<()> {
    if let Some(anchor) = anchor
        && let Ok(rel) = dir.strip_prefix(anchor)
    {
        let mut cur = anchor.to_path_buf();
        verify_not_symlink(&cur)?;
        for component in rel.components() {
            cur.push(component);
            verify_not_symlink(&cur)?;
        }
    }
    verify_not_symlink(dir)?;
    fs::create_dir_all(dir)?;
    verify_not_symlink(dir)?;
    if let Some(anchor) = anchor
        && let Ok(rel) = dir.strip_prefix(anchor)
    {
        let mut cur = anchor.to_path_buf();
        for component in rel.components() {
            cur.push(component);
            verify_not_symlink(&cur)?;
        }
    }
    Ok(())
}

fn try_lock_file(path: &Path) -> MemoryResult<Option<SessionLaneGuard>> {
    verify_not_symlink(path)?;
    let mut opts = OpenOptions::new();
    opts.read(true).write(true).create(true).truncate(false);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(libc_o_nofollow());
    }
    let file = opts.open(path)?;
    match file.try_lock_exclusive() {
        Ok(()) => Ok(Some(SessionLaneGuard { file: Some(file) })),
        Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => Ok(None),
        Err(error) => Err(error.into()),
    }
}

#[cfg(unix)]
fn libc_o_nofollow() -> i32 {
    #[cfg(any(target_os = "macos", target_os = "ios", target_os = "freebsd"))]
    {
        0x0100
    }
    #[cfg(not(any(target_os = "macos", target_os = "ios", target_os = "freebsd")))]
    {
        0o400000
    }
}

#[derive(Debug)]
pub struct SessionLaneGuard {
    file: Option<File>,
}

impl SessionLaneGuard {
    pub fn release(mut self) -> MemoryResult<()> {
        if let Some(file) = self.file.take() {
            FileExt::unlock(&file)?;
        }
        Ok(())
    }
}

impl Drop for SessionLaneGuard {
    fn drop(&mut self) {
        if let Some(file) = self.file.take() {
            let _ = FileExt::unlock(&file);
        }
    }
}

fn lane_name(collection: &str, session_id: Option<&str>) -> String {
    let session = session_id.unwrap_or("shared");
    format!(
        "{}__{}",
        sanitize_lane_part(collection),
        sanitize_lane_part(session)
    )
}

fn sanitize_lane_part(input: &str) -> String {
    let output = input
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() || matches!(character, '-' | '_') {
                character
            } else {
                '-'
            }
        })
        .collect::<String>()
        .trim_matches('-')
        .to_string();
    if output.is_empty() {
        "default".to_string()
    } else {
        output
    }
}

fn resolve_lock_dir(root: Option<&Path>) -> PathBuf {
    resolve_lock_dir_with(root, |name| env::var_os(name), env::home_dir, env::temp_dir)
}

fn resolve_lock_dir_with(
    root: Option<&Path>,
    env_var: impl Fn(&str) -> Option<OsString>,
    home_dir: impl Fn() -> Option<PathBuf>,
    temp_dir: impl Fn() -> PathBuf,
) -> PathBuf {
    if let Some(dir) = env_var("ARTESIAN_LANE_LOCK_DIR")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
    {
        return dir;
    }
    if let Some(root) = root.filter(|path| !path.as_os_str().is_empty()) {
        return root.join("locks");
    }
    if let Some(xdg) = env_var("XDG_CACHE_HOME")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .filter(|path| path.is_absolute())
    {
        return xdg.join("artesian").join("locks");
    }
    #[cfg(not(unix))]
    if let Some(local) = env_var("LOCALAPPDATA")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .filter(|path| path.is_absolute())
    {
        return local.join("artesian").join("locks");
    }
    let home = env_var("HOME")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from);
    #[cfg(not(unix))]
    let home = home.or_else(|| {
        env_var("USERPROFILE")
            .filter(|value| !value.is_empty())
            .map(PathBuf::from)
    });
    if let Some(home) = home.or_else(home_dir).filter(|path| path.is_absolute()) {
        return home.join(".cache").join("artesian").join("locks");
    }
    temp_dir().join(user_scoped_temp_locks_dir())
}

fn user_scoped_temp_locks_dir() -> String {
    #[cfg(all(unix, feature = "vector"))]
    {
        format!("artesian-locks-{}", nix::unistd::Uid::effective())
    }
    #[cfg(not(all(unix, feature = "vector")))]
    {
        let user = env::var("USER")
            .or_else(|_| env::var("LOGNAME"))
            .or_else(|_| env::var("USERNAME"))
            .ok()
            .filter(|value| !value.trim().is_empty())
            .unwrap_or_else(|| std::process::id().to_string());
        format!("artesian-locks-{}", sanitize_lane_part(&user))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    #[test]
    fn resolves_lock_dir_precedence_without_cwd_fallback() {
        let env_map = |pairs: &[(&str, &str)]| {
            let map: HashMap<String, OsString> = pairs
                .iter()
                .map(|(k, v)| ((*k).to_string(), OsString::from(v)))
                .collect();
            move |key: &str| map.get(key).cloned()
        };

        let explicit = resolve_lock_dir_with(
            Some(Path::new("/var/lib/artesian")),
            env_map(&[
                ("ARTESIAN_LANE_LOCK_DIR", "/custom/locks"),
                ("XDG_CACHE_HOME", "/xdg"),
                ("HOME", "/home/user"),
            ]),
            || Some(PathBuf::from("/home/user")),
            || PathBuf::from("/tmp"),
        );
        assert_eq!(explicit, PathBuf::from("/custom/locks"));

        let rooted = resolve_lock_dir_with(
            Some(Path::new("/var/lib/artesian")),
            env_map(&[
                ("ARTESIAN_LANE_LOCK_DIR", ""),
                ("XDG_CACHE_HOME", "/xdg"),
                ("HOME", "/home/user"),
            ]),
            || Some(PathBuf::from("/home/user")),
            || PathBuf::from("/tmp"),
        );
        assert_eq!(rooted, PathBuf::from("/var/lib/artesian/locks"));

        let xdg = resolve_lock_dir_with(
            Some(Path::new("")),
            env_map(&[("XDG_CACHE_HOME", "/xdg/cache"), ("HOME", "/home/user")]),
            || Some(PathBuf::from("/home/user")),
            || PathBuf::from("/tmp"),
        );
        assert_eq!(xdg, PathBuf::from("/xdg/cache/artesian/locks"));

        let home_fallback = resolve_lock_dir_with(
            None,
            env_map(&[("XDG_CACHE_HOME", "relative/cache"), ("HOME", "/home/user")]),
            || Some(PathBuf::from("/home/user")),
            || PathBuf::from("/tmp"),
        );
        assert_eq!(
            home_fallback,
            PathBuf::from("/home/user/.cache/artesian/locks")
        );

        let temp_fallback = resolve_lock_dir_with(
            None,
            env_map(&[]),
            || None,
            || PathBuf::from("/tmp/artesian-test-tmp"),
        );
        assert_eq!(
            temp_fallback,
            PathBuf::from("/tmp/artesian-test-tmp").join(user_scoped_temp_locks_dir())
        );
    }

    #[test]
    fn try_acquire_lane_blocks_reentrant_contention_and_releases() {
        let dir =
            std::env::temp_dir().join(format!("artesian-lane-lock-test-{}", std::process::id(),));
        let _ = fs::remove_dir_all(&dir);
        let lock = SessionLaneLock::new(&dir);
        let first = lock
            .try_acquire_lane("upkeep__homelab")
            .expect("first try")
            .expect("acquired");
        assert!(
            lock.try_acquire_lane("upkeep__homelab")
                .expect("second try")
                .is_none()
        );
        drop(first);
        assert!(
            lock.try_acquire_lane("upkeep__homelab")
                .expect("reacquire")
                .is_some()
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn m12_lane_lock_rejects_symlinked_dir_and_leaf() {
        let base =
            std::env::temp_dir().join(format!("artesian-lane-lock-m12-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let root = base.join("collection");
        let outside = base.join("outside");
        fs::create_dir_all(&root).unwrap();
        fs::create_dir_all(&outside).unwrap();

        let symlink_locks = root.join("locks");
        std::os::unix::fs::symlink(&outside, &symlink_locks).unwrap();
        let lock = SessionLaneLock::for_root(&root);
        assert!(
            lock.try_acquire_lane("lane-a").is_err(),
            "M-12: symlinked locks dir must be rejected"
        );
        fs::remove_file(&symlink_locks).unwrap();

        fs::create_dir_all(&symlink_locks).unwrap();
        let target_file = outside.join("target.lock");
        fs::write(&target_file, b"").unwrap();
        let symlink_leaf = symlink_locks.join("lane-b.lock");
        std::os::unix::fs::symlink(&target_file, &symlink_leaf).unwrap();
        assert!(
            lock.try_acquire_lane("lane-b").is_err(),
            "M-12: symlinked lock leaf must be rejected"
        );
        let _ = fs::remove_dir_all(&base);
    }
}
