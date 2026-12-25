# SPDX-License-Identifier: Apache-2.0
"""Exercise the plugin launcher as separate processes with a fixture GitHub release."""
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tarfile
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "plugins/artesian/bin/artesian-mcp"
PIN = json.loads((ROOT / "plugins/artesian/plugin.json").read_text())["version"]
NEXT = ".".join([*PIN.split(".")[:2], str(int(PIN.split(".")[2]) + 1)])
_parts = list(map(int, PIN.split(".")))
if _parts[2] > 0:
    PREVIOUS = f"{_parts[0]}.{_parts[1]}.{_parts[2] - 1}"
elif _parts[1] > 0:
    PREVIOUS = f"{_parts[0]}.{_parts[1] - 1}.99"
else:
    PREVIOUS = f"{max(0, _parts[0] - 1)}.99.99"
TARGETS = {("Darwin", "arm64"): "aarch64-apple-darwin", ("Linux", "x86_64"): "x86_64-unknown-linux-gnu"}
TARGET = TARGETS.get((platform.system(), platform.machine()))

# sitecustomize intercepts only the two GitHub routes the real launcher may use.
FIXTURE_NETWORK = '''
import os
from pathlib import Path
import time
import urllib.request

def fixture_urlopen(url, timeout):
    root = Path(os.environ["ARTESIAN_TEST_GITHUB"])
    time.sleep(float(os.environ.get("ARTESIAN_TEST_DELAY", 0)))
    with (root / "requests").open("a") as log:
        print(url, file=log)
    if url.startswith("https://api.github.com/repos/aquifer-labs/artesian/releases/"):
        return (root / "api" / url.split("/releases/", 1)[1]).open("rb")
    if url.startswith("https://github.com/aquifer-labs/artesian/releases/download/"):
        return (root / "assets" / url.rsplit("/", 1)[1]).open("rb")
    raise AssertionError(f"unexpected URL: {url}")

urllib.request.urlopen = fixture_urlopen
'''


@unittest.skipUnless(TARGET, "the release launcher supports Apple Silicon macOS and x86_64 Linux")
class PluginLauncherTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cache = self.root / "cache/artesian/plugin"
        self.config = self.root / "settings/artesian"
        self.config.mkdir(parents=True)
        (self.root / "assets").mkdir()
        (self.root / "api/tags").mkdir(parents=True)
        (self.root / "sitecustomize.py").write_text(FIXTURE_NETWORK)
        self.env = {
            "PATH": os.defpath,
            "PYTHONPATH": str(self.root),
            "ARTESIAN_BIN": str(self.root / "no-system-runtime"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "XDG_CACHE_HOME": str(self.root / "cache"),
            "XDG_CONFIG_HOME": str(self.config.parent),
            "ARTESIAN_TEST_GITHUB": str(self.root),
        }

    def publish(self, version=PIN, *, contents=None, entry_type=tarfile.REGTYPE, bad_digest=False):
        name = f"artesian-{version}-{TARGET}.tar.gz"
        if contents is None:
            contents = f'#!/bin/sh\nif [ "$1" = "--version" ]; then echo "artesian {version}"; else printf "%s\\n" "{version}" "$@"; fi\n'.encode()
        member = tarfile.TarInfo("artesian")
        member.type = entry_type
        member.size = len(contents) if member.isfile() else 0
        if member.issym():
            member.linkname = "unrelated"
        path = self.root / "assets" / name
        with tarfile.open(path, "w:gz") as archive:
            archive.addfile(member, io.BytesIO(contents) if member.isfile() else None)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        asset = {"name": name, "size": path.stat().st_size, "digest": "sha256:" + ("0" * 64 if bad_digest else digest)}
        release = json.dumps({"tag_name": "v" + version, "draft": False, "prerelease": False, "assets": [asset]})
        (self.root / "api/tags" / ("v" + version)).write_text(release)
        (self.root / "api/latest").write_text(release)

    def launch(self, *args, **env):
        return subprocess.Popen(
            [sys.executable, str(LAUNCHER), *args], cwd=self.root, env={**self.env, **env},
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )

    def result(self, process, *, success=True):
        stdout, stderr = process.communicate(timeout=10)
        if success:
            self.assertEqual(process.returncode, 0, stderr)
        else:
            self.assertNotEqual(process.returncode, 0)
        return stdout.splitlines(), stderr

    def requests(self):
        return (self.root / "requests").read_text().splitlines()

    def test_asset_integrity_before_cache_activation(self):
        for kwargs in [
            {"bad_digest": True},
            {"contents": b"not an executable"},
            {"entry_type": tarfile.SYMTYPE},
            {"entry_type": tarfile.DIRTYPE},
            {"contents": b'#!/bin/sh\necho "artesian 99.0.0"\n'},
        ]:
            with self.subTest(kwargs=kwargs):
                self.publish(**kwargs)
                self.result(self.launch(), success=False)
                self.assertFalse((self.cache / PIN).exists())
        self.publish()
        self.result(self.launch())

    def test_concurrent_first_launch_fetches_and_activates_one_runtime(self):
        self.publish()
        processes = [self.launch() for _ in range(8)]
        for process in processes:
            stdout, _ = self.result(process)
            self.assertEqual(stdout[:2], [PIN, "--plugin-memory"])
        self.assertEqual(len(self.requests()), 2)
        self.assertEqual((self.cache / PIN / "artesian-mcp").readlink(), Path("artesian"))

    def test_cache_survives_failed_update_and_advances_on_retry(self):
        self.result(self.launch(), success=False)
        self.publish()
        self.result(self.launch())
        count = len(self.requests())
        self.result(self.launch())
        self.assertEqual(len(self.requests()), count)
        (self.root / "api/latest").unlink()
        os.utime(self.cache / "last-check", (0, 0))
        stdout, stderr = self.result(self.launch())
        self.assertEqual(stdout[0], PIN)
        self.assertIn("update deferred", stderr)
        self.publish(NEXT)
        os.utime(self.cache / "last-check", (0, 0))
        self.assertEqual(self.result(self.launch())[0][0], NEXT)
        self.assertEqual(self.result(self.launch(ARTESIAN_PLUGIN_AUTO_UPDATE="0"))[0][0], PIN)

    def test_config_selection_and_explicit_pin(self):
        self.publish()
        (self.root / "artesian.toml").write_text("")
        stdout, _ = self.result(self.launch(ARTESIAN_PLUGIN_AUTO_UPDATE="0"))
        self.assertTrue(self.requests()[0].endswith("/tags/v" + PIN))
        self.assertEqual(stdout[1:3], ["--plugin-memory", "--root"])
        default = self.config / "artesian.toml"
        default.write_text("")
        self.assertEqual(self.result(self.launch())[0][2:], ["--config", str(default)])
        explicit = self.root / "a path with spaces.toml"
        explicit.write_text("")
        self.assertEqual(self.result(self.launch(ARTESIAN_CONFIG=str(explicit)))[0][2:], ["--config", str(explicit)])
        self.result(self.launch(ARTESIAN_CONFIG="relative.toml"), success=False)

    def test_manifest_pin_supersedes_older_cache_even_after_recent_check(self):
        old = self.cache / PREVIOUS
        old.mkdir(parents=True)
        binary = old / "artesian"
        binary.write_text(f'#!/bin/sh\necho "{PREVIOUS}"\n')
        binary.chmod(0o700)
        (old / "artesian-mcp").symlink_to("artesian")
        (self.cache / "last-check").write_bytes(b"1")
        self.publish()

        stdout, _ = self.result(self.launch())
        self.assertEqual(stdout[:2], [PIN, "--plugin-memory"])
        self.assertTrue(self.requests()[0].endswith("/latest"))

    def test_cold_start_uses_pin_when_latest_has_an_unsupported_interface(self):
        self.publish()
        self.publish("2.0.0")
        self.assertEqual(self.result(self.launch())[0][0], PIN)
        self.assertEqual(len(self.requests()), 3)
        self.assertTrue(self.requests()[1].endswith("/tags/v" + PIN))

    def test_partial_latest_on_cold_start_falls_back_to_published_pin(self):
        self.publish()
        self.publish(NEXT)
        latest = self.root / "api/latest"
        release = json.loads(latest.read_text())
        release["assets"] = []
        latest.write_text(json.dumps(release))
        self.assertEqual(self.result(self.launch())[0][0], PIN)
        self.assertFalse((self.cache / NEXT).exists())

    def test_bad_upgrade_never_replaces_the_verified_pin(self):
        self.publish()
        self.publish(NEXT, bad_digest=True)
        self.assertEqual(self.result(self.launch())[0][0], PIN)
        good = (self.cache / PIN / "artesian").read_bytes()
        os.utime(self.cache / "last-check", (0, 0))
        stdout, stderr = self.result(self.launch())
        self.assertEqual(stdout[0], PIN)
        self.assertIn("digest mismatch", stderr)
        self.assertEqual((self.cache / PIN / "artesian").read_bytes(), good)
        self.assertFalse((self.cache / NEXT).exists())

    def test_damaged_cached_install_is_repaired_after_verifying_replacement(self):
        self.publish()
        self.result(self.launch())
        folder = self.cache / PIN
        binary = folder / "artesian"
        for mode in [0o600, 0o777]:
            with self.subTest(mode=mode):
                binary.chmod(mode)
                self.assertEqual(self.result(self.launch())[0][0], PIN)
                self.assertEqual(binary.stat().st_mode & 0o777, 0o700)
        external = self.root / "external"
        external.write_text("#!/bin/sh\necho WRONG\n")
        external.chmod(0o700)
        alias = folder / "artesian-mcp"
        alias.unlink()
        alias.symlink_to(external)
        self.assertEqual(self.result(self.launch())[0][0], PIN)
        self.assertEqual(alias.readlink(), Path("artesian"))
        self.assertTrue(external.exists())

    def test_cold_lock_has_a_deadline(self):
        self.cache.mkdir(parents=True)
        with (self.cache / "update.lock").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            script = (
                "import runpy, sys; f = runpy.run_path(sys.argv[1])['main']; "
                "f.__globals__['STARTUP_TIMEOUT'] = 0.1; f()"
            )
            result = subprocess.run(
                [sys.executable, "-c", script, str(LAUNCHER)],
                env=self.env, cwd=self.root, capture_output=True, text=True, timeout=3,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("startup deadline", result.stderr)

    def test_prepare_fetches_an_update_without_starting_mcp(self):
        self.publish()
        self.assertEqual(self.result(self.launch("--prepare"))[0], ["artesian plugin runtime ready: " + PIN])
        self.publish(NEXT)
        self.assertEqual(self.result(self.launch())[0][0], PIN)
        self.assertEqual(self.result(self.launch("--prepare"))[0], ["artesian plugin runtime ready: " + NEXT])
        self.assertEqual(self.result(self.launch())[0][0], NEXT)

    def test_slow_warm_update_serves_the_cached_runtime_by_the_deadline(self):
        self.publish()
        self.result(self.launch())
        os.utime(self.cache / "last-check", (0, 0))
        script = (
            "import runpy, sys; f = runpy.run_path(sys.argv[1])['main']; "
            "f.__globals__['WARM_UPDATE_TIMEOUT'] = 0.1; f()"
        )
        result = subprocess.run(
            [sys.executable, "-c", script, str(LAUNCHER)],
            cwd=self.root, env={**self.env, "ARTESIAN_TEST_DELAY": "10"},
            capture_output=True, text=True, timeout=3, check=True,
        )
        self.assertIn("startup deadline", result.stderr)
        self.assertEqual(result.stdout.splitlines()[0], PIN)

    def test_cache_control_files_never_follow_symlinks(self):
        self.publish()
        self.cache.mkdir(parents=True)
        external = self.root / "external"
        external.write_text("unchanged")
        for name in ["update.lock", "last-check"]:
            with self.subTest(name=name):
                path = self.cache / name
                path.symlink_to(external)
                self.result(self.launch(), success=False)
                self.assertEqual(external.read_text(), "unchanged")
                path.unlink()

    def test_updater_directory_cannot_redirect_into_an_unrelated_tree(self):
        self.publish()
        external = self.root / "unrelated"
        external.mkdir()
        self.cache.parent.parent.mkdir()
        self.cache.parent.symlink_to(external, target_is_directory=True)
        self.result(self.launch(), success=False)
        self.assertEqual(list(external.iterdir()), [])

    def test_config_pin_file_works_without_environment_overrides(self):
        self.publish()
        self.publish(NEXT)
        self.assertEqual(self.result(self.launch())[0][0], NEXT)
        (self.config / "disable-plugin-updates").touch()
        self.assertEqual(self.result(self.launch())[0][0], PIN)
        self.assertTrue(self.requests()[-2].endswith("/tags/v" + PIN))


if __name__ == "__main__":
    unittest.main()
