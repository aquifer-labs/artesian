// SPDX-License-Identifier: Apache-2.0

use std::{
    env,
    ffi::OsString,
    fs::{self, OpenOptions},
    io::ErrorKind,
    path::{Path, PathBuf},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use serde::{Deserialize, Serialize};
use tokio::time;

use crate::{MemoryError, MemoryResult};

const DEFAULT_TIMEOUT: Duration = Duration::from_secs(5);
const POLL_INTERVAL: Duration = Duration::from_millis(25);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionLaneLock {
    root: PathBuf,
    timeout: Duration,
}

impl SessionLaneLock {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            timeout: DEFAULT_TIMEOUT,
        }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn for_root(root: impl AsRef<Path>) -> Self {
        Self::new(resolve_lock_dir(Some(root.as_ref())))
    }

    pub fn default_rooted() -> Self {
        Self::new(resolve_lock_dir(None))
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    pub async fn acquire(
        &self,
        collection: &str,
        session_id: Option<&str>,
    ) -> MemoryResult<SessionLaneGuard> {
        let lane = lane_name(collection, session_id);
        let path = self.root.join(format!("{lane}.lock"));
        fs::create_dir_all(&self.root)?;
        let started = Instant::now();
        loop {
            match OpenOptions::new().write(true).create_new(true).open(&path) {
                Ok(file) => {
                    serde_json::to_writer_pretty(
                        file,
                        &LaneLockFile {
                            version: 1,
                            owner_pid: std::process::id(),
                            lane: lane.clone(),
                            created_at_unix_ms: now_unix_ms(),
                        },
                    )?;
                    return Ok(SessionLaneGuard { path, active: true });
                }
                Err(error) if error.kind() == ErrorKind::AlreadyExists => {
                    remove_stale_lock(&path)?;
                    if started.elapsed() >= self.timeout {
                        return Err(MemoryError::LaneLockTimeout {
                            lane,
                            timeout_millis: self.timeout.as_millis(),
                        });
                    }
                    time::sleep(POLL_INTERVAL).await;
                }
                Err(error) => return Err(error.into()),
            }
        }
    }
}

#[derive(Debug)]
pub struct SessionLaneGuard {
    path: PathBuf,
    active: bool,
}

impl SessionLaneGuard {
    pub fn release(mut self) -> MemoryResult<()> {
        self.release_inner()?;
        Ok(())
    }

    fn release_inner(&mut self) -> std::io::Result<()> {
        if !self.active {
            return Ok(());
        }
        match fs::remove_file(&self.path) {
            Ok(()) => {}
            Err(error) if error.kind() == ErrorKind::NotFound => {}
            Err(error) => return Err(error),
        }
        self.active = false;
        Ok(())
    }
}

impl Drop for SessionLaneGuard {
    fn drop(&mut self) {
        let _ = self.release_inner();
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct LaneLockFile {
    version: u32,
    owner_pid: u32,
    lane: String,
    created_at_unix_ms: u128,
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

fn remove_stale_lock(path: &Path) -> std::io::Result<()> {
    let text = match fs::read_to_string(path) {
        Ok(text) => text,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error),
    };
    let Ok(lock) = serde_json::from_str::<LaneLockFile>(&text) else {
        return Ok(());
    };
    if !process_alive(lock.owner_pid) {
        match fs::remove_file(path) {
            Ok(()) => {}
            Err(error) if error.kind() == ErrorKind::NotFound => {}
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

#[cfg(unix)]
fn process_alive(pid: u32) -> bool {
    std::process::Command::new("kill")
        .args(["-0", &pid.to_string()])
        .status()
        .is_ok_and(|status| status.success())
}

#[cfg(not(unix))]
fn process_alive(pid: u32) -> bool {
    pid == std::process::id()
}

fn now_unix_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_millis())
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
    if let Some(home) = env_var("HOME")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .or_else(home_dir)
        .filter(|path| path.is_absolute())
    {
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
}
