"""在启动器持锁期间准备本模块的固定资源；推理进程只读缓存。"""

import argparse
import hashlib
import io
import json
import os
import tempfile
import urllib.request
from importlib import import_module
from pathlib import Path
from typing import TypedDict


class Asset(TypedDict):
    url: str
    size: int
    sha256: str


WEIGHTS = "panns.pth"
LABELS = "class_labels_indices.csv"
FILES: dict[str, Asset] = json.loads(
    Path(__file__).with_name("assets.json").read_bytes()
)


def models() -> Path:
    root = Path(os.environ["TENON_MODULE_CACHE"])
    if not root.is_absolute() or root.resolve(strict=True) != root:
        raise ValueError("invalid module cache")
    return root / "models"


def asset_path(folder: Path, name: str) -> Path:
    digest = FILES[name]["sha256"]
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("invalid SHA-256")
    return folder / f"{digest}-{name}"


def verify(stream: io.BufferedReader, name: str) -> None:
    asset = FILES[name]
    if stream.seek(0, 2) != asset["size"]:
        raise ValueError(f"incorrect asset size: {name}")
    stream.seek(0)
    if hashlib.file_digest(stream, "sha256").hexdigest() != asset["sha256"]:
        raise ValueError(f"incorrect asset digest: {name}")
    stream.seek(0)


def prepare(folder: Path, sources: Path | None = None) -> None:
    if folder.is_symlink() or set(FILES) != {WEIGHTS, LABELS}:
        raise ValueError("invalid model cache or manifest")
    folder.mkdir(mode=0o700, exist_ok=True)
    for name, asset in FILES.items():
        target = asset_path(folder, name)
        if target.is_symlink() or (target.exists() and not target.is_file()):
            raise ValueError("unexpected asset path")
        try:
            with target.open("rb") as cached:
                verify(cached, name)
            continue
        except FileNotFoundError, ValueError:
            pass
        # 只在资源缺失或损坏时准备。显式的本地来源失败不回退到联网。
        with tempfile.TemporaryDirectory(dir=folder, prefix=".prepare-") as tmp:
            stage = Path(tmp) / name
            with (
                (sources / name).open("rb")
                if sources is not None
                else urllib.request.urlopen(asset["url"], timeout=90) as src,
                stage.open("xb") as dst,
            ):
                while block := src.read(1 << 20):
                    if dst.tell() + len(block) > asset["size"]:
                        raise ValueError(f"oversized asset: {name}")
                    dst.write(block)
            with stage.open("rb") as stream:
                verify(stream, name)
            stage.replace(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, help="只从此目录导入模型资源")
    args = parser.parse_args()
    # 缓存完整不代表原生依赖可以加载。此处不加载权重或执行推理。
    for module in ("tenon_sdk", "torch", "torchaudio.functional"):
        import_module(module)
    prepare(models(), args.sources)
