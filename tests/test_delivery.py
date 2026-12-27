"""源码交付不需要预先生成环境、下载模型或运行宿主。"""

import hashlib
import os
import platform
import shutil
import socket
import subprocess
import tarfile
import tomllib
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from modules.ambient.prepare import FILES, LABELS, WEIGHTS
from modules.common.decoder import BIN
from tools.build_decoder import SOURCES, verify

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "vendor"


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class DeliveryTests(TestCase):
    def test_manifest_selects_only_runtime_inputs(self) -> None:
        manifest = tomllib.loads((ROOT / "package.toml").read_text())
        selected = manifest["package"]["files"]
        self.assertEqual(
            set(selected),
            {
                "launch",
                "modules/ambient/",
                "modules/asr/",
                "modules/common/",
                "vendor/",
                "pyproject.toml",
                "uv.lock",
                ".python-version",
                "LICENSE",
                "NOTICE",
            },
        )
        for item in selected:
            self.assertTrue((ROOT / item).exists(), item)
        self.assertEqual({m["id"] for m in manifest["modules"]}, {"ambient", "asr"})
        for module in manifest["modules"]:
            self.assertEqual(module["command"], ["./launch", module["id"]])
            self.assertTrue(module["pipe"])
            self.assertTrue(1000 <= module["startup_timeout_ms"] <= 600000)
        self.assertEqual(set(FILES), {WEIGHTS, LABELS})
        self.assertTrue(
            all(asset["url"].startswith("https://") for asset in FILES.values())
        )
        self.assertEqual((ROOT / ".python-version").read_text().strip(), "3.14.8")
        lock = tomllib.loads((ROOT / "uv.lock").read_text())
        project = next(p for p in lock["package"] if p["name"] == "eupho-audio")
        self.assertEqual(project["version"], manifest["package"]["version"])
        self.assertEqual(
            {p["name"] for p in project["dependencies"]}, {"tenon-module-sdk"}
        )
        self.assertEqual(
            {p["name"] for p in project["dev-dependencies"]["ambient"]},
            {"torch", "torchaudio", "numpy"},
        )
        for name in ("torch", "torchaudio"):
            packages = [p for p in lock["package"] if p["name"] == name]
            self.assertEqual(len(packages), 2)
            for arch in ("aarch64", "x86_64"):
                (wheel,) = [
                    p["wheels"][0]
                    for p in packages
                    if f"_{arch}.whl" in p["source"]["url"]
                ]
                self.assertIn("/whl/cpu/", wheel["url"])
                self.assertRegex(wheel["hash"], r"^sha256:[0-9a-f]{64}$")

    def test_npu_project_is_not_installed_for_ambient(self) -> None:
        path = ROOT / "modules/asr/npu"
        manifest = tomllib.loads((path / "pyproject.toml").read_text())
        self.assertEqual(manifest["project"]["requires-python"], ">=3.12,<3.13")
        lock = tomllib.loads((path / "uv.lock").read_text())
        pins = {p["name"]: p["version"] for p in lock["package"]}
        self.assertEqual(pins["torch"], pins["torch-npu"])
        self.assertIn("transformers", pins)
        self.assertNotIn("torchaudio", pins)
        control = tomllib.loads((ROOT / "uv.lock").read_text())
        self.assertFalse(
            any(p["name"] in {"torch-npu", "transformers"} for p in control["package"])
        )

    def test_uv_archives_and_executables(self) -> None:
        folder = VENDOR / "uv"
        for arch in ("aarch64", "x86_64"):
            name = f"uv-{arch}-unknown-linux-musl"
            archive = folder / (name + ".tar.gz")
            self.assertEqual(
                (folder / f"{arch}.archive.sha256").read_text().split(),
                [digest(archive), archive.name],
            )
            with tarfile.open(archive) as tar:
                entry = tar.getmember(name + "/uv")
                self.assertTrue(entry.isfile())
                stream = tar.extractfile(entry)
                assert stream is not None
                with stream:
                    self.assertEqual(
                        hashlib.sha256(stream.read()).hexdigest(),
                        (folder / f"{arch}.binary.sha256").read_text().split()[0],
                    )

    def test_decoder_integrity_and_architectures(self) -> None:
        folder = VENDOR / "decoder"
        hashes = {
            line.split()[1]: line.split()[0]
            for line in (folder / "SHA256SUMS").read_text().splitlines()
        }
        self.assertEqual(len(hashes), 4)
        self.assertEqual(BIN, folder / platform.machine())
        for arch, machine in (("aarch64", 183), ("x86_64", 62)):
            for tool in ("ffmpeg", "ffprobe"):
                path = folder / arch / tool
                self.assertTrue(os.access(path, os.X_OK))
                self.assertEqual(digest(path), hashes[f"{arch}/{tool}"])
                with path.open("rb") as file:
                    header = file.read(20)
                self.assertEqual(header[:6], b"\x7fELF\x02\x01")
                self.assertEqual(int.from_bytes(header[18:20], "little"), machine)
                if arch == platform.machine():
                    verify(path)
        source = folder / "share/source"
        for filename, (_, checksum) in SOURCES.items():
            self.assertEqual(digest(source / filename), checksum)
        # The shipped build script must match the binaries, not future build tooling.
        self.assertEqual(
            digest(source / "build_decoder.py"),
            "5f04333ca577f8689603c36230ff96bd51367679dfaa1b7324b663b5f7429496",
        )

    def test_reject_bad_launch_before_preparation(self) -> None:
        with TemporaryDirectory() as tmp:
            cache = Path(tmp)
            for folder, args in (
                (tmp, ["unknown"]),
                (tmp, ["asr", "--unknown"]),
                (tmp, ["ambient", "--unknown"]),
                (tmp, ["ambient", "--sources", tmp]),
                ("relative", ["ambient"]),
                (str(ROOT), ["ambient"]),
                (str(cache / "missing"), ["ambient"]),
            ):
                result = subprocess.run(
                    ["./launch", *args],
                    cwd=ROOT,
                    env={"TENON_MODULE_CACHE": folder},
                    input=b"",
                    capture_output=True,
                    timeout=3,
                    check=False,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(result.stdout)
            self.assertEqual(list(cache.iterdir()), [])

    def test_offline_first_launch_preserves_protocol_input(self) -> None:
        # 独立测试包和最小工具替身；不改动仓库中的程序或校验值。
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "package"
            cache = Path(tmp) / "private cache"
            # mkdir(parents=True) 的 mode 不适用于中间目录；像 Tenon 一样显式创建缓存根。
            cache.mkdir(mode=0o700)
            uv_name = f"uv-0.13.6-{platform.machine()}"
            for path in (root / "vendor/uv", cache / "venv/bin"):
                path.mkdir(parents=True, mode=0o700)
            shutil.copy(ROOT / "launch", root)
            shutil.copy(ROOT / ".python-version", root)
            (root / "vendor/decoder").symlink_to(
                VENDOR / "decoder", target_is_directory=True
            )
            uv = cache / uv_name
            uv.write_text("""#!/bin/sh
set -eu
if read -r line; then exit 4; fi
[ ! -S "/proc/self/fd/$TEST_FD" ] || exit 12
case " $* " in *' --group ambient '*) ;; *) exit 5 ;; esac
case " $* " in *' --offline '*) ;; *) exit 6 ;; esac
echo 'sync diagnostic'
""")
            uv.chmod(0o700)
            (root / f"vendor/uv/{platform.machine()}.binary.sha256").write_text(
                f"{digest(uv)}  {uv_name}\n"
            )
            python = cache / "venv/bin/python"
            python.write_text("""#!/bin/sh
set -eu
case "$2" in
  modules/ambient/prepare.py)
    if read -r line; then exit 7; fi
    [ ! -S "/proc/self/fd/$TEST_FD" ] || exit 13
    echo 'prepare diagnostic' ;;
  modules/ambient/main.py)
    [ -S "/proc/self/fd/$TEST_FD" ] || exit 14
    read -r line; printf '%s\\n' "$line" ;;
  *) exit 8 ;;
esac
""")
            python.chmod(0o700)
            # 模拟 Tenon 继承的交付通道；不使用公网或本地监听地址。
            host, channel = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
            self.addCleanup(host.close)
            self.addCleanup(channel.close)
            fd = channel.fileno()
            for args in (["--prewarm"], []):
                res = subprocess.run(
                    ["./launch", "ambient", *args],
                    cwd=root,
                    env={"TENON_MODULE_CACHE": str(cache), "TEST_FD": str(fd)},
                    pass_fds=(fd,),
                    input=b"initialize\n",
                    capture_output=True,
                    timeout=5,
                    check=True,
                )
                self.assertEqual(res.stdout, b"" if args else b"initialize\n")
                self.assertIn(b"prepare diagnostic", res.stderr)
