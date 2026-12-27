// SPDX-License-Identifier: Apache-2.0

use std::{
    env, fmt,
    fs::{self, File},
    io,
    path::{Path, PathBuf},
    process::Command,
    sync::OnceLock,
};

#[cfg(unix)]
use std::os::unix::fs::MetadataExt;

#[cfg(unix)]
use nix::unistd::geteuid;
use sha2::{Digest, Sha256};

use super::{
    HOMEBREW_FORMULA,
    processes::{ImageId, ProcessImage},
};

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) struct Release([u32; 3]);

impl Release {
    pub(super) fn parse(value: &str) -> Option<Self> {
        let version = value
            .split('.')
            .map(|part| {
                let value: u32 = part.parse().ok()?;
                (value.to_string() == part).then_some(value)
            })
            .collect::<Option<Vec<_>>>()?;
        Some(Self(version.try_into().ok()?))
    }

    fn from_keg(name: &str) -> Option<Self> {
        let Some((version, revision)) = name.split_once('_') else {
            return Self::parse(name);
        };
        revision.parse::<u32>().ok()?;
        Self::parse(version)
    }
}

impl fmt::Display for Release {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        let [major, minor, patch] = self.0;
        write!(out, "{major}.{minor}.{patch}")
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Provenance {
    Homebrew,
    PluginCache,
    RunningUpdater,
    IdenticalCopy,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct RuntimeRelease {
    pub(super) release: Release,
    pub(super) provenance: Provenance,
}

type DigestBytes = [u8; 32];

struct Executable {
    id: ImageId,
    file: File,
    len: u64,
    modified: std::time::SystemTime,
    runtime: RuntimeRelease,
    digest: OnceLock<Option<DigestBytes>>,
}

impl Executable {
    fn read(path: &Path, runtime: RuntimeRelease) -> io::Result<Self> {
        Self::from_file(File::open(path)?, runtime)
    }

    fn from_file(file: File, runtime: RuntimeRelease) -> io::Result<Self> {
        let metadata = file.metadata()?;
        #[cfg(unix)]
        let executable = metadata.mode() & 0o111 != 0;
        #[cfg(not(unix))]
        let executable = true;
        if !trusted_file(&metadata) || !executable {
            return Err(io::Error::other("executable is not owned and protected"));
        }
        Ok(Self {
            id: ImageId::from_metadata(&metadata),
            len: metadata.len(),
            modified: metadata.modified()?,
            file,
            runtime,
            digest: OnceLock::new(),
        })
    }

    fn unchanged(&self) -> bool {
        self.file.metadata().is_ok_and(|metadata| {
            trusted_file(&metadata)
                && metadata.len() == self.len
                && metadata.modified().ok() == Some(self.modified)
        })
    }

    fn digest(&self) -> Option<DigestBytes> {
        if !self.unchanged() {
            return None;
        }
        *self.digest.get_or_init(|| digest_file(&self.file).ok())
    }
}

fn digest_file(mut file: &File) -> io::Result<DigestBytes> {
    let mut digest = Sha256::new();
    io::copy(&mut file, &mut digest)?;
    Ok(digest.finalize().into())
}

fn trusted_file(metadata: &fs::Metadata) -> bool {
    metadata.is_file() && trusted_owner(metadata)
}

fn trusted_owner(#[cfg_attr(not(unix), allow(unused_variables))] metadata: &fs::Metadata) -> bool {
    #[cfg(unix)]
    {
        (metadata.uid() == geteuid().as_raw() || metadata.uid() == 0)
            && metadata.mode() & 0o022 == 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

#[derive(Debug)]
pub(super) struct BrewInstall {
    pub(super) cellar: PathBuf,
    pub(super) prefix: PathBuf,
}

impl BrewInstall {
    pub(super) fn detect() -> Option<Self> {
        fn brew_path(option: &str) -> Option<PathBuf> {
            let output = Command::new("brew")
                .env("HOMEBREW_NO_AUTO_UPDATE", "1")
                .args([option, HOMEBREW_FORMULA])
                .output()
                .ok()?;
            if !output.status.success() {
                return None;
            }
            let stdout = std::str::from_utf8(&output.stdout).ok()?;
            let path = PathBuf::from(stdout.trim());
            (path.is_absolute() && path.file_name()?.to_str()? == "artesian").then_some(path)
        }

        Some(Self {
            cellar: brew_path("--cellar")?.canonicalize().ok()?,
            prefix: brew_path("--prefix")?,
        })
    }
}

/// Keep release files open across Homebrew cleanup so a removed file's inode cannot be reused.
#[derive(Default)]
pub(super) struct ReleaseCatalog {
    binaries: Vec<Executable>,
    pub(super) reference: Option<Release>,
    pub(super) active_homebrew: Option<Release>,
}

impl ReleaseCatalog {
    pub(super) fn read(brew: Option<&BrewInstall>, cache: Option<&Path>) -> Self {
        let mut catalog = Self::default();
        if let Some(brew) = brew {
            let active = brew.prefix.canonicalize().ok();
            catalog.add_releases(&brew.cellar, Provenance::Homebrew, active.as_deref());
        }
        if let Some(cache) = cache.filter(|path| path.is_absolute()) {
            let launcher_root = cache.join("artesian");
            let plugin = launcher_root.join("plugin");
            // Match the installer’s trusted, user-owned runtime directories.
            if [launcher_root, plugin.clone()].iter().all(|directory| {
                directory
                    .symlink_metadata()
                    .is_ok_and(|metadata| metadata.is_dir() && owned_by_current_user(&metadata))
            }) && let Ok(plugin) = plugin.canonicalize()
            {
                catalog.add_releases(&plugin, Provenance::PluginCache, None);
            }
        }
        catalog.reference = catalog
            .active_homebrew
            .or_else(|| Release::parse(env!("CARGO_PKG_VERSION")));
        catalog
    }

    fn add_releases(&mut self, root: &Path, provenance: Provenance, active: Option<&Path>) {
        let Ok(entries) = root.read_dir() else { return };
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(metadata) = path.symlink_metadata() else {
                continue;
            };
            if !metadata.is_dir() || !trusted_owner(&metadata) {
                continue;
            }
            let name = entry.file_name();
            let Some(name) = name.to_str() else { continue };
            let release = match provenance {
                Provenance::Homebrew => {
                    Release::from_keg(name).filter(|release| official_brew_receipt(&path, *release))
                }
                Provenance::PluginCache
                    if owned_by_current_user(&metadata)
                        && path.join("artesian-mcp").read_link().ok().as_deref()
                            == Some(Path::new("artesian"))
                        && path
                            .join("artesian")
                            .symlink_metadata()
                            .is_ok_and(|metadata| {
                                metadata.is_file() && owned_by_current_user(&metadata)
                            }) =>
                {
                    Release::parse(name)
                }
                _ => None,
            };
            let Some(release) = release else { continue };
            let bin = match provenance {
                Provenance::Homebrew => path.join("bin"),
                _ => path.clone(),
            };
            let before = self.binaries.len();
            #[cfg(windows)]
            const BIN_NAMES: &[&str] = &["artesian.exe", "artesian-mcp.exe"];
            #[cfg(not(windows))]
            const BIN_NAMES: &[&str] = &["artesian", "artesian-mcp"];
            for name in BIN_NAMES {
                let path = bin.join(name);
                let Some(target) = path
                    .canonicalize()
                    .ok()
                    .filter(|target| target.parent() == Some(&bin))
                else {
                    continue;
                };
                if let Ok(binary) = Executable::read(
                    &target,
                    RuntimeRelease {
                        release,
                        provenance,
                    },
                ) {
                    self.binaries.push(binary);
                }
            }
            if self.binaries.len() != before && active == Some(path.as_path()) {
                self.active_homebrew = Some(release);
            }
        }
    }

    pub(super) fn remember(&mut self, before: Self) {
        self.binaries.extend(before.binaries);
    }

    pub(super) fn recognize_self(&mut self) {
        let Some(release) = Release::parse(env!("CARGO_PKG_VERSION")) else {
            return;
        };
        let Ok(image) = super::processes::observe(std::process::id(), None) else {
            return;
        };
        if self.by_id(image.id).is_none()
            && let Ok(file) = image.open_image()
            && let Ok(executable) = Executable::from_file(
                file,
                RuntimeRelease {
                    release,
                    provenance: Provenance::RunningUpdater,
                },
            )
        {
            self.binaries.push(executable);
        }
    }

    pub(super) fn installed_version(&self, path: &Path) -> Option<Release> {
        let id = ImageId::from_metadata(&path.metadata().ok()?);
        self.by_id(id).map(|runtime| runtime.release)
    }

    fn by_id(&self, id: ImageId) -> Option<RuntimeRelease> {
        let mut matches = self
            .binaries
            .iter()
            .filter(|binary| binary.id == id && binary.unchanged());
        let first = matches.next()?.runtime;
        matches
            .all(|binary| binary.runtime == first)
            .then_some(first)
    }

    pub(super) fn running_version(&self, process: &ProcessImage) -> Option<RuntimeRelease> {
        if let Some(runtime) = self.by_id(process.id) {
            return Some(runtime);
        }

        // A byte-identical copy has the same version. A different image needs independent
        // release evidence, even when its launch name or apparent location resembles a package.
        let file = process.open_image().ok()?;
        let size = file.metadata().ok()?.len();
        let alternatives = self.binaries.iter().filter(|known| known.len == size);
        let mut matching_release = None;
        let mut digest = None;
        for known in alternatives {
            let Some(known_digest) = known.digest() else {
                continue;
            };
            let candidate_digest = match digest {
                Some(digest) => digest,
                None => {
                    let calculated = digest_file(&file).ok()?;
                    digest = Some(calculated);
                    calculated
                }
            };
            if candidate_digest != known_digest {
                continue;
            }
            if matching_release.is_some_and(|release| release != known.runtime.release) {
                return None;
            }
            matching_release = Some(known.runtime.release);
        }
        matching_release.map(|release| RuntimeRelease {
            release,
            provenance: Provenance::IdenticalCopy,
        })
    }
}

fn owned_by_current_user(
    #[cfg_attr(not(unix), allow(unused_variables))] metadata: &fs::Metadata,
) -> bool {
    #[cfg(unix)]
    {
        metadata.uid() == geteuid().as_raw() && metadata.mode() & 0o022 == 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

fn official_brew_receipt(keg: &Path, release: Release) -> bool {
    let path = keg.join("INSTALL_RECEIPT.json");
    let Ok(metadata) = path.symlink_metadata() else {
        return false;
    };
    if !trusted_file(&metadata) || metadata.len() > 1024 * 1024 {
        return false;
    }
    fs::read(&path)
        .ok()
        .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
        .is_some_and(|receipt| {
            receipt
                .pointer("/source/tap")
                .and_then(serde_json::Value::as_str)
                == Some("aquifer-labs/tap")
                && receipt
                    .pointer("/source/versions/stable")
                    .filter(|value| !value.is_null())
                    .is_none_or(|value| value.as_str().and_then(Release::parse) == Some(release))
        })
}
