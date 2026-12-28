# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Windows support in the shared Artesian plugin launcher."""

import hashlib
import importlib.machinery
import importlib.util
import io
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock
import zipfile


ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = ROOT / "plugins/artesian/bin/artesian-mcp"


def load_launcher():
    loader = importlib.machinery.SourceFileLoader("artesian_mcp_win_test", str(LAUNCHER))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


def make_zip_bytes(entries):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries:
            if isinstance(data, zipfile.ZipInfo):
                zf.writestr(data, b"x")
            else:
                zf.writestr(name, data)
    return buf.getvalue()


class WindowsLauncherTests(unittest.TestCase):
    def setUp(self):
        self.launcher = load_launcher()

    def test_windows_targets_and_archive_names(self):
        self.assertEqual(
            self.launcher.TARGETS[("Windows", "AMD64")], "x86_64-pc-windows-msvc"
        )
        self.assertEqual(
            self.launcher.TARGETS[("Windows", "x86_64")], "x86_64-pc-windows-msvc"
        )
        self.assertEqual(
            self.launcher.archive_name("0.8.5", "x86_64-pc-windows-msvc"),
            "artesian-0.8.5-x86_64-pc-windows-msvc.zip",
        )
        self.assertEqual(
            self.launcher.archive_name("0.8.5", "x86_64-unknown-linux-gnu"),
            "artesian-0.8.5-x86_64-unknown-linux-gnu.tar.gz",
        )

    def test_windows_cache_and_config_home_resolution(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            local_app = Path(tmp) / "local"
            app_data = Path(tmp) / "roaming"
            xdg_cache = Path(tmp) / "xdg-cache"
            xdg_cfg = Path(tmp) / "xdg-cfg"

            with mock.patch.object(self.launcher, "is_windows", return_value=True):
                self.assertEqual(
                    self.launcher.default_cache_home(home, {"LOCALAPPDATA": str(local_app)}),
                    local_app,
                )
                self.assertEqual(
                    self.launcher.default_cache_home(
                        home, {"LOCALAPPDATA": str(local_app), "XDG_CACHE_HOME": str(xdg_cache)}
                    ),
                    xdg_cache,
                )
                self.assertEqual(
                    self.launcher.default_config_home(home, {"APPDATA": str(app_data)}),
                    app_data,
                )
                (home / ".config" / "artesian").mkdir(parents=True)
                self.assertEqual(
                    self.launcher.default_config_home(home, {"APPDATA": str(app_data)}),
                    home / ".config",
                )
                (app_data / "artesian").mkdir(parents=True)
                self.assertEqual(
                    self.launcher.default_config_home(home, {"APPDATA": str(app_data)}),
                    app_data,
                )
                self.assertEqual(
                    self.launcher.default_config_home(
                        home, {"APPDATA": str(app_data), "XDG_CONFIG_HOME": str(xdg_cfg)}
                    ),
                    xdg_cfg,
                )

    def test_install_zip_verifies_sha256_and_skips_symlink(self):
        version = self.launcher.VERSION
        target = "x86_64-pc-windows-msvc"
        payload = make_zip_bytes([("artesian.exe", b"MZ-fake-artesian-binary")])
        digest = hashlib.sha256(payload).hexdigest()
        release = {
            "assets": [
                {
                    "name": f"artesian-{version}-{target}.zip",
                    "size": len(payload),
                    "digest": f"sha256:{digest}",
                }
            ]
        }

        class FakeResponse(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.close()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (
                mock.patch.object(
                    self.launcher, "urlopen", return_value=FakeResponse(payload)
                ),
                mock.patch.object(
                    self.launcher.subprocess,
                    "check_output",
                    return_value=f"artesian {version}\n".encode("utf-8"),
                ) as check_output,
            ):
                installed = self.launcher.install(root, release, version, target)

            self.assertEqual(installed, root / version / "artesian.exe")
            self.assertEqual(installed.read_bytes(), b"MZ-fake-artesian-binary")
            self.assertFalse((root / version / "artesian-mcp").exists())
            check_output.assert_called_once()
            self.assertEqual(check_output.call_args.args[0][1], "--version")

    def test_install_zip_rejects_sha256_mismatch(self):
        version = self.launcher.VERSION
        target = "x86_64-pc-windows-msvc"
        payload = make_zip_bytes([("artesian.exe", b"MZ-fake")])
        release = {
            "assets": [
                {
                    "name": f"artesian-{version}-{target}.zip",
                    "size": len(payload),
                    "digest": "sha256:" + "0" * 64,
                }
            ]
        }

        class FakeResponse(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.close()

        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                self.launcher, "urlopen", return_value=FakeResponse(payload)
            ):
                with self.assertRaisesRegex(ValueError, "digest mismatch"):
                    self.launcher.install(Path(tmp), release, version, target)

    def test_install_zip_rejects_version_mismatch(self):
        version = self.launcher.VERSION
        target = "x86_64-pc-windows-msvc"
        payload = make_zip_bytes([("artesian.exe", b"MZ-fake")])
        digest = hashlib.sha256(payload).hexdigest()
        release = {
            "assets": [
                {
                    "name": f"artesian-{version}-{target}.zip",
                    "size": len(payload),
                    "digest": f"sha256:{digest}",
                }
            ]
        }

        class FakeResponse(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.close()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (
                mock.patch.object(
                    self.launcher, "urlopen", return_value=FakeResponse(payload)
                ),
                mock.patch.object(
                    self.launcher.subprocess,
                    "check_output",
                    return_value=b"artesian 0.5.99\n",
                ),
            ):
                with self.assertRaisesRegex(ValueError, "version differs"):
                    self.launcher.install(root, release, version, target)
            self.assertFalse((root / version).exists())

    def test_install_zip_rejects_missing_exe_and_symlink_entry(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "artesian.exe"
            missing_zip = Path(tmp) / "missing.zip"
            missing_zip.write_bytes(make_zip_bytes([("other.exe", b"data")]))
            with self.assertRaisesRegex(ValueError, "missing artesian.exe"):
                self.launcher.extract_release_binary(
                    missing_zip, "x86_64-pc-windows-msvc", dest
                )

            sym_info = zipfile.ZipInfo("artesian.exe")
            sym_info.external_attr = 0o120777 << 16
            sym_zip = Path(tmp) / "symlink.zip"
            sym_zip.write_bytes(make_zip_bytes([(sym_info, sym_info)]))
            with self.assertRaisesRegex(ValueError, "invalid release executable"):
                self.launcher.extract_release_binary(
                    sym_zip, "x86_64-pc-windows-msvc", dest
                )

    def test_install_zip_extracts_companion_onnxruntime_dlls(self):
        version = self.launcher.VERSION
        target = "x86_64-pc-windows-msvc"
        payload = make_zip_bytes(
            [
                ("artesian.exe", b"MZ-fake-artesian-binary"),
                ("onnxruntime.dll", b"MZ-ort-main"),
                ("onnxruntime_providers_shared.dll", b"MZ-ort-shared"),
                ("other.dll", b"MZ-unrelated"),
                ("sub/onnxruntime.dll", b"MZ-nested"),
            ]
        )
        digest = hashlib.sha256(payload).hexdigest()
        release = {
            "assets": [
                {
                    "name": f"artesian-{version}-{target}.zip",
                    "size": len(payload),
                    "digest": f"sha256:{digest}",
                }
            ]
        }

        class FakeResponse(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.close()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (
                mock.patch.object(
                    self.launcher, "urlopen", return_value=FakeResponse(payload)
                ),
                mock.patch.object(
                    self.launcher.subprocess,
                    "check_output",
                    return_value=f"artesian {version}\n".encode("utf-8"),
                ),
            ):
                installed = self.launcher.install(root, release, version, target)

            install_dir = root / version
            self.assertEqual(installed, install_dir / "artesian.exe")
            self.assertEqual((install_dir / "onnxruntime.dll").read_bytes(), b"MZ-ort-main")
            self.assertEqual(
                (install_dir / "onnxruntime_providers_shared.dll").read_bytes(),
                b"MZ-ort-shared",
            )
            self.assertFalse((install_dir / "other.dll").exists())
            self.assertFalse((install_dir / "sub").exists())

    def test_extract_zip_rejects_symlink_onnxruntime_dll(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "artesian.exe"
            sym_dll = zipfile.ZipInfo("onnxruntime.dll")
            sym_dll.external_attr = 0o120777 << 16
            sym_zip = Path(tmp) / "symlink-dll.zip"
            sym_zip.write_bytes(
                make_zip_bytes(
                    [
                        ("artesian.exe", b"MZ-fake"),
                        (sym_dll, sym_dll),
                    ]
                )
            )
            with self.assertRaisesRegex(ValueError, "invalid release library"):
                self.launcher.extract_release_binary(
                    sym_zip, "x86_64-pc-windows-msvc", dest
                )

    def test_windows_mcp_launch_uses_subprocess_call_with_mcp_subcommand(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "artesian.exe"
            exe.write_bytes(b"MZ")
            cfg = Path(tmp) / "artesian.toml"
            cfg.write_text("", encoding="utf-8")

            with (
                mock.patch.object(self.launcher, "is_windows", return_value=True),
                mock.patch.object(
                    self.launcher, "resolve_binary", return_value=(exe, self.launcher.VERSION, "cache")
                ),
                mock.patch.dict(self.launcher.os.environ, {"ARTESIAN_CONFIG": str(cfg)}, clear=False),
                mock.patch.object(self.launcher.subprocess, "call", return_value=0) as call_mock,
                mock.patch.object(self.launcher.os, "execv", side_effect=AssertionError("execv forbidden on Windows")),
            ):
                with self.assertRaises(SystemExit) as exited:
                    self.launcher.main([])
                self.assertEqual(exited.exception.code, 0)
                call_mock.assert_called_once_with(
                    [str(exe), "mcp", "--plugin-memory", "--config", str(cfg)]
                )

    def test_windows_system_sibling_mcp_exe_preferred(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "artesian.exe"
            sibling = Path(tmp) / "artesian-mcp.exe"
            exe.write_bytes(b"MZ")
            sibling.write_bytes(b"MZ")
            with mock.patch.object(self.launcher, "is_windows", return_value=True):
                target, argv = self.launcher.mcp_command(exe, "system", ["--root", "C:\\mem"])
                self.assertEqual(target, sibling)
                self.assertEqual(argv, [str(sibling), "--plugin-memory", "--root", "C:\\mem"])

                sibling.unlink()
                target, argv = self.launcher.mcp_command(exe, "system", ["--root", "C:\\mem"])
                self.assertEqual(target, exe)
                self.assertEqual(argv, [str(exe), "mcp", "--plugin-memory", "--root", "C:\\mem"])

    def test_windows_cached_runtime_accepts_exe_without_symlink(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ver_dir = root / self.launcher.VERSION
            ver_dir.mkdir()
            exe = ver_dir / "artesian.exe"
            exe.write_bytes(b"MZ")
            with mock.patch.object(self.launcher, "is_windows", return_value=True):
                found = self.launcher.cached_runtime(root, auto=True)
                self.assertEqual(found, exe)

    @unittest.skipUnless(shutil.which("node"), "Node.js required")
    def test_node_run_launcher_executes_mcp_prepare_and_cli_hooks(self):
        run_launcher = ROOT / "plugins/artesian/bin/run-launcher.mjs"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_bin = root / "fake-bin"
            fake_bin.mkdir()
            if os.name == "nt":
                fake_artesian = fake_bin / "artesian.cmd"
                fake_artesian.write_text(
                    "@echo off\r\n"
                    'if "%~1"=="--version" (echo artesian 0.6.99& exit /b 0)\r\n'
                    "echo args:%*\r\n",
                    encoding="utf-8",
                )
            else:
                fake_artesian = fake_bin / "artesian"
                fake_artesian.write_text(
                    "#!/bin/sh\n"
                    'if [ "$1" = "--version" ]; then echo "artesian 0.6.99"; exit 0; fi\n'
                    'echo "args:$*"\n',
                    encoding="utf-8",
                )
                fake_artesian.chmod(0o755)

            env = {
                **os.environ,
                "ARTESIAN_BIN": str(fake_artesian),
                "PATH": f"{ROOT / 'plugins/artesian/bin'}{os.pathsep}{fake_bin}{os.pathsep}{os.environ.get('PATH', '')}",
            }
            prep = subprocess.run(
                ["node", str(run_launcher), "artesian-mcp", "--prepare"],
                cwd=root,
                env=env,
                capture_output=True,
                encoding="utf-8",
                timeout=15,
            )
            self.assertEqual(prep.returncode, 0, prep.stderr)
            self.assertEqual(prep.stdout.strip(), "artesian plugin runtime ready: 0.6.99")

            cli = subprocess.run(
                ["node", str(run_launcher), "artesian", "hooks", "claude", "session-start"],
                cwd=root,
                env=env,
                capture_output=True,
                encoding="utf-8",
                timeout=15,
            )
            self.assertEqual(cli.returncode, 0, cli.stderr)
            self.assertEqual(cli.stdout.strip(), "args:hooks claude session-start")

            bad = subprocess.run(
                ["node", str(run_launcher), "../evil"],
                cwd=root,
                env=env,
                capture_output=True,
                encoding="utf-8",
                timeout=15,
            )
            self.assertEqual(bad.returncode, 2)


if __name__ == "__main__":
    unittest.main()
