# SPDX-License-Identifier: Apache-2.0
"""Resolve and execute a single verified Artesian binary across all agent plugins."""

import fcntl
import hashlib
from http.client import HTTPException
import json
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
from urllib.request import urlopen


VERSION = "0.5.29"
MIN_VERSION = (0, 5, 12)  # First release with --plugin-memory.
REPO = "aquifer-labs/artesian"
API = f"https://api.github.com/repos/{REPO}/releases"
TARGETS = {
    ("Darwin", "arm64"): "aarch64-apple-darwin",
    ("Linux", "x86_64"): "x86_64-unknown-linux-gnu",
}
SYSTEM_CANDIDATES = (
    "/opt/homebrew/opt/artesian/bin/artesian",
    "/opt/homebrew/bin/artesian",
    "/usr/local/opt/artesian/bin/artesian",
    "/usr/local/bin/artesian",
)
CHECK_INTERVAL = 86400
STARTUP_TIMEOUT = 90
WARM_UPDATE_TIMEOUT = 7  # Leave time for native handshake inside a 10s host timeout.
MAX_ARCHIVE = 128 * 1024 * 1024
RELEASE_ERRORS = (
    OSError,
    EOFError,
    HTTPException,
    ValueError,
    KeyError,
    tarfile.TarError,
    subprocess.SubprocessError,
)


class StartupDeadline(Exception):
    """The host cannot wait indefinitely for a download or a concurrent installer."""


PREPARATION_ERRORS = RELEASE_ERRORS + (StartupDeadline,)


def deadline_expired(_signal, _frame):
    raise StartupDeadline("runtime preparation exceeded its startup deadline")


def version_number(value):
    if not isinstance(value, str) or not re.fullmatch(r"0\.5\.(0|[1-9][0-9]{0,8})", value):
        raise ValueError("incompatible release version")
    result = tuple(map(int, value.split(".")))
    if result < MIN_VERSION:
        raise ValueError("release predates the plugin interface")
    return result


def safe_entry(info, kind):
    return kind(info.st_mode) and info.st_uid == os.getuid() and not info.st_mode & 0o022


def trusted_executable(info):
    return (
        stat.S_ISREG(info.st_mode)
        and info.st_uid in (os.getuid(), 0)
        and not (info.st_mode & 0o022)
        and bool(info.st_mode & 0o111)
    )


def _is_inside(path, directory):
    try:
        path.resolve().relative_to(directory.resolve())
        return True
    except ValueError:
        return False


def _probe_artesian_version(path, minimum):
    try:
        output = subprocess.check_output(
            [str(path), "--version"], timeout=5, stderr=subprocess.DEVNULL
        ).decode("utf-8", errors="ignore").strip()
    except (OSError, subprocess.SubprocessError):
        return None
    if not output.startswith("artesian "):
        return None
    ver_str = output.removeprefix("artesian ").strip()
    try:
        number = version_number(ver_str)
    except ValueError:
        return None
    if number < minimum:
        return None
    return number, ver_str


def system_runtime(minimum, require_manifest_version=True):
    """Return a compatible trusted system binary (ARTESIAN_BIN -> brew/standard paths -> PATH)."""
    self_dir = Path(__file__).resolve().parent
    explicit = os.environ.get("ARTESIAN_BIN", "").strip()
    if explicit:
        candidate = Path(explicit)
        if not candidate.is_absolute():
            return None
        try:
            resolved = candidate.resolve(strict=True)
            if _is_inside(resolved, self_dir) or not trusted_executable(resolved.stat()):
                return None
        except OSError:
            return None
        probed = _probe_artesian_version(resolved, MIN_VERSION)
        if probed is not None:
            return candidate, probed[1], "ARTESIAN_BIN"
        return None

    floor = minimum if require_manifest_version else MIN_VERSION
    seen = set()
    candidates = [Path(p) for p in SYSTEM_CANDIDATES]
    for directory in os.environ.get("PATH", "").split(os.pathsep):
        if directory:
            candidates.append(Path(directory) / "artesian")
    for candidate in candidates:
        try:
            resolved = candidate.resolve(strict=True)
        except OSError:
            continue
        if resolved in seen or _is_inside(resolved, self_dir):
            continue
        seen.add(resolved)
        try:
            if not trusted_executable(resolved.stat()):
                continue
        except OSError:
            continue
        probed = _probe_artesian_version(candidate, floor)
        if probed is not None:
            return candidate, probed[1], "system"
    return None


def release_info(endpoint):
    with urlopen(f"{API}/{endpoint}", timeout=5) as response:
        raw = response.read(2_000_001)
    if len(raw) > 2_000_000:
        raise ValueError("oversized release metadata")
    release = json.loads(raw)
    if (
        not isinstance(release, dict)
        or release.get("draft") is not False
        or release.get("prerelease") is not False
        or not isinstance(release.get("tag_name"), str)
        or not isinstance(release.get("assets"), list)
    ):
        raise ValueError("expected a stable GitHub release")
    return release


def install(root, release, version, target):
    archive = f"artesian-{version}-{target}.tar.gz"
    asset = next((a for a in release["assets"] if isinstance(a, dict) and a.get("name") == archive), None)
    if not asset or not isinstance(asset.get("digest"), str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", asset["digest"]):
        raise ValueError(f"release has no verified digest for {archive}")
    if not isinstance(asset.get("size"), int) or not 0 < asset["size"] <= MAX_ARCHIVE:
        raise ValueError("invalid archive size")
    url = f"https://github.com/{REPO}/releases/download/v{version}/{archive}"
    with tempfile.TemporaryDirectory(dir=root) as stage:
        stage = Path(stage)
        digest = hashlib.sha256()
        size = 0
        packed = stage / "release.tgz"
        with urlopen(url, timeout=15) as response, packed.open("wb") as stream:
            for chunk in iter(lambda: response.read(128 * 1024), b""):
                size += len(chunk)
                if size > asset["size"]:
                    raise ValueError("oversized release archive")
                digest.update(chunk)
                stream.write(chunk)
        if size != asset["size"] or f"sha256:{digest.hexdigest()}" != asset["digest"]:
            raise ValueError("release archive digest mismatch")
        ready = stage / "ready"
        ready.mkdir()
        binary = ready / "artesian"
        with tarfile.open(packed, "r:gz") as tar:
            member = tar.getmember("artesian")
            if not member.isfile() or not 0 < member.size <= MAX_ARCHIVE:
                raise ValueError("invalid release executable")
            with tar.extractfile(member) as src, binary.open("wb") as dest:
                shutil.copyfileobj(src, dest)
        binary.chmod(0o700)
        if subprocess.check_output([binary, "--version"], timeout=10).decode().strip() != f"artesian {version}":
            raise ValueError("binary version differs from release tag")
        (ready / "artesian-mcp").symlink_to("artesian")
        destination = root / version
        if os.path.lexists(destination):
            quarantine = Path(tempfile.mkdtemp(prefix=".invalid-", dir=root))
            destination.rename(quarantine / version)
        ready.rename(destination)
        return destination / "artesian"


def cached_runtime(root, auto):
    candidates = []
    minimum = version_number(VERSION)
    for directory in root.iterdir():
        if not auto and directory.name != VERSION:
            continue
        try:
            number = version_number(directory.name)
            if number < minimum:
                continue
            binary = directory / "artesian"
            if (
                safe_entry(directory.lstat(), stat.S_ISDIR)
                and safe_entry(binary.lstat(), stat.S_ISREG)
                and os.access(binary, os.X_OK)
            ):
                candidates.append((number, binary))
        except (OSError, ValueError):
            continue
    return max(candidates)[1] if candidates else None


def cache_file(path):
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NONBLOCK | os.O_NOFOLLOW, 0o600)
    if not safe_entry(os.fstat(fd), stat.S_ISREG):
        os.close(fd)
        raise ValueError(f"unsafe cache file: {path.name}")
    return os.fdopen(fd, "r+b", buffering=0)


def fetch_runtime(root, target, endpoint, current):
    release = release_info(endpoint)
    version = release["tag_name"].removeprefix("v")
    number = version_number(version)
    if (
        release["tag_name"] != "v" + version
        or number < version_number(VERSION)
        or (endpoint != "latest" and version != VERSION)
    ):
        raise ValueError("release does not match the plugin")
    if current and number <= version_number(current.parent.name):
        return current
    return install(root, release, version, target)


def resolve_runtime(prepare=False):
    """Return (binary_path, version_str, source_label)."""
    minimum = version_number(VERSION)
    found = system_runtime(minimum)
    if found is not None:
        return found

    target = TARGETS.get((platform.system(), platform.machine()))
    if target is None:
        raise ValueError("no release for this operating system and architecture")
    home = Path.home()
    cache = Path(os.environ.get("XDG_CACHE_HOME") or home / ".cache")
    config_home = Path(os.environ.get("XDG_CONFIG_HOME") or home / ".config")
    if not cache.is_absolute() or not config_home.is_absolute():
        raise ValueError("cache and config paths must be absolute")
    auto = os.environ.get("ARTESIAN_PLUGIN_AUTO_UPDATE") != "0" and not (
        config_home / "artesian/disable-plugin-updates"
    ).exists()
    root = cache / "artesian/plugin"
    cache_home = root.parent.parent
    for path in (cache_home, root.parent, root):
        path.mkdir(mode=0o700, parents=path == cache_home, exist_ok=True)
        info = path.stat() if path == cache_home else path.lstat()
        if not safe_entry(info, stat.S_ISDIR):
            raise ValueError("the plugin cache must be a directory writable only by its owner")

    current = cached_runtime(root, auto)
    if current and not auto:
        return current, current.parent.name, "cache"

    signal.signal(signal.SIGALRM, deadline_expired)
    warm_start = current is not None and not prepare
    signal.setitimer(signal.ITIMER_REAL, WARM_UPDATE_TIMEOUT if warm_start else STARTUP_TIMEOUT)
    try:
        with cache_file(root / "update.lock") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | (fcntl.LOCK_NB if warm_start else 0))
            except BlockingIOError:
                return current, current.parent.name, "cache"
            current = cached_runtime(root, auto)
            with cache_file(root / "last-check") as stamp:
                age = time.time() - os.fstat(stamp.fileno()).st_mtime
                if current and (not auto or (not prepare and stamp.read(1) and 0 <= age < CHECK_INTERVAL)):
                    return current, current.parent.name, "cache"
                os.pwrite(stamp.fileno(), b"1", 0)
                pin = f"tags/v{VERSION}"
                try:
                    binary = fetch_runtime(root, target, "latest" if auto else pin, current)
                except RELEASE_ERRORS as error:
                    if current or not auto:
                        raise
                    print(f"artesian: latest runtime unavailable ({error}); checking {pin}", file=sys.stderr)
                    binary = fetch_runtime(root, target, pin, None)
                return binary, binary.parent.name, "cache"
    except PREPARATION_ERRORS as error:
        if current is None:
            raise
        print(f"artesian: update deferred ({error}); using {current.parent.name}", file=sys.stderr)
        return current, current.parent.name, "cache"
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


def config_args():
    """Return canonical config/root CLI flags for --plugin-memory."""
    home = Path.home()
    config_home = Path(os.environ.get("XDG_CONFIG_HOME") or home / ".config")
    explicit = os.environ.get("ARTESIAN_CONFIG")
    config = Path(explicit) if explicit else config_home / "artesian/artesian.toml"
    if not config_home.is_absolute() or not config.is_absolute():
        raise ValueError("config paths must be absolute")
    if explicit or config.exists():
        return ["--config", str(config)]
    return ["--root", str(home / ".artesian/plugin-memory")]


def exec_mcp(args=()):
    os.umask(0o077)
    prepare = list(args) == ["--prepare"]
    if args and not prepare:
        raise ValueError("usage: artesian-mcp [--prepare]")
    binary, version, source = resolve_runtime(prepare=prepare)
    if prepare:
        print(f"artesian plugin runtime ready: {version} ({source}: {binary})")
        return
    settings = config_args()
    sibling = binary.parent / "artesian-mcp"
    if sibling.is_file() and os.access(sibling, os.X_OK):
        os.execv(str(sibling), [str(sibling), "--plugin-memory", *settings])
    os.execv(str(binary), ["artesian-mcp", "--plugin-memory", *settings])


def exec_cli(args=()):
    os.umask(0o077)
    binary, _version, _source = resolve_runtime(prepare=False)
    os.execv(str(binary), ["artesian", *args])
