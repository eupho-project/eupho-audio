"""在启动器持锁期间准备本模块的固定资源；推理进程只读缓存。"""

import argparse
import io
import json
import sys
from importlib import import_module
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from modules.common import assets
from modules.common.assets import Asset, models

WEIGHTS = "panns.pth"
LABELS = "class_labels_indices.csv"
FILES: dict[str, Asset] = json.loads(
    Path(__file__).with_name("assets.json").read_bytes()
)


def asset_path(folder: Path, name: str) -> Path:
    digest = FILES[name]["sha256"]
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("invalid SHA-256")
    return folder / f"{digest}-{name}"


def verify(stream: io.BufferedReader, name: str) -> None:
    assets.verify(stream, name, FILES[name])


def prepare(folder: Path, sources: Path | None = None) -> None:
    if folder.is_symlink() or set(FILES) != {WEIGHTS, LABELS}:
        raise ValueError("invalid model cache or manifest")
    folder.mkdir(mode=0o700, exist_ok=True)
    for name, asset in FILES.items():
        assets.ensure(asset_path(folder, name), name, asset, sources)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, help="只从此目录导入模型资源")
    args = parser.parse_args()
    # 缓存完整不代表原生依赖可以加载。此处不加载权重或执行推理。
    for module in ("tenon_sdk", "torch", "torchaudio.functional"):
        import_module(module)
    prepare(models(), args.sources)
