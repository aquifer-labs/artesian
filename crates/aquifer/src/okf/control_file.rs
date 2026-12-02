// SPDX-License-Identifier: Apache-2.0

use std::path::PathBuf;

use futures_util::{FutureExt, future::BoxFuture};

use super::disk;
use crate::{
    MemoryError, MemoryResult,
    control::{
        CONTROL_ID_PREFIX, ControlStorage, MAX_STORED_CONTROL_BYTES, WriteAck, address_suffix,
    },
};

pub(crate) struct FileControlStorage {
    root: PathBuf,
}

impl FileControlStorage {
    pub(crate) fn new(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into().join(".artesian-control-v1"),
        }
    }
}

fn file(address: &str) -> MemoryResult<PathBuf> {
    let address =
        address_suffix(address).ok_or_else(|| disk::invalid("invalid file control address"))?;
    Ok(PathBuf::from(format!("{address}.json")))
}

fn blocking<T: Send + 'static>(
    work: impl FnOnce() -> MemoryResult<T> + Send + 'static,
) -> BoxFuture<'static, MemoryResult<T>> {
    async move {
        tokio::task::spawn_blocking(work)
            .await
            .map_err(|error| MemoryError::Backend(error.to_string()))?
    }
    .boxed()
}

#[cfg(unix)]
fn sync_parent_of(path: &std::path::Path) -> MemoryResult<()> {
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| std::path::Path::new("."));
    std::fs::File::open(parent)?.sync_all()?;
    Ok(())
}

impl ControlStorage for FileControlStorage {
    fn list_head_addresses<'a>(
        &'a self,
        namespace: &'a str,
    ) -> BoxFuture<'a, MemoryResult<Vec<String>>> {
        let root = self.root.clone();
        let prefix = format!("{namespace}-");
        blocking(move || {
            let Some(dir) = disk::open_root(&root, false)? else {
                return Ok(Vec::new());
            };
            disk::consistent_read(Some(&dir), || {
                let mut addresses = Vec::new();
                for entry in dir.entries()? {
                    let name = entry?.file_name();
                    if let Some(suffix) = name.to_str().and_then(|name| name.strip_suffix(".json"))
                        && suffix.starts_with(&prefix)
                    {
                        let address = format!("{CONTROL_ID_PREFIX}{suffix}");
                        if address_suffix(&address).is_some() {
                            addresses.push(address);
                        }
                    }
                }
                Ok(addresses)
            })
        })
    }

    fn read<'a>(&'a self, address: &'a str) -> BoxFuture<'a, MemoryResult<Option<String>>> {
        let root = self.root.clone();
        let file = file(address);
        blocking(move || {
            let file = file?;
            let Some(dir) = disk::open_root(&root, false)? else {
                return Ok(None);
            };
            disk::consistent_read(Some(&dir), || {
                disk::original(&dir, &file, MAX_STORED_CONTROL_BYTES)
            })
        })
    }

    fn compare_exchange<'a>(
        &'a self,
        address: &'a str,
        expected: Option<&'a str>,
        replacement: &'a str,
    ) -> BoxFuture<'a, MemoryResult<WriteAck>> {
        let root = self.root.clone();
        let file = file(address);
        let expected = expected.map(str::to_owned);
        let replacement = replacement.to_owned();
        blocking(move || {
            let file = file?;
            #[cfg(unix)]
            let missing_parents = {
                let mut missing = Vec::new();
                for parent in root.ancestors().skip(1) {
                    if parent.as_os_str().is_empty() || parent.try_exists()? {
                        break;
                    }
                    missing.push(parent);
                }
                missing
            };
            let dir = disk::open_root(&root, true)?
                .ok_or_else(|| disk::invalid("control directory is missing"))?;
            let _guard = disk::lock(&dir)?;
            let current = disk::original(&dir, &file, MAX_STORED_CONTROL_BYTES)?;
            if expected == current {
                disk::publish(&dir, &file, &replacement, current.as_deref())?;
            }
            #[cfg(unix)]
            {
                dir.open(".")?.sync_all()?;
                sync_parent_of(&root)?;
                for parent in missing_parents {
                    sync_parent_of(parent)?;
                }
            }
            Ok(WriteAck::Received)
        })
    }

    #[cfg(unix)]
    fn confirm_durable(&self) -> BoxFuture<'_, MemoryResult<()>> {
        let root = self.root.clone();
        blocking(move || {
            let dir = disk::open_root(&root, false)?
                .ok_or_else(|| disk::invalid("control directory is missing"))?;
            let _guard = disk::lock(&dir)?;
            dir.open(".")?.sync_all()?;
            sync_parent_of(&root)
        })
    }
}
