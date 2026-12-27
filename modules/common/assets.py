"""Digest-pinned resources. Called only while the launcher owns the preparation lock."""

import hashlib
import io
import os
import stat
import tempfile
import urllib.request
from pathlib import Path
from typing import TypedDict


class Asset(TypedDict):
    url: str
    size: int
    sha256: str


def models() -> Path:
    root = Path(os.environ["TENON_MODULE_CACHE"])
    if not root.is_absolute() or root.resolve(strict=True) != root:
        raise ValueError("invalid module cache")
    return root / "models"


def verify(stream: io.BufferedReader, name: str, asset: Asset) -> None:
    if stream.seek(0, 2) != asset["size"]:
        raise ValueError(f"incorrect asset size: {name}")
    stream.seek(0)
    if hashlib.file_digest(stream, "sha256").hexdigest() != asset["sha256"]:
        raise ValueError(f"incorrect asset digest: {name}")
    stream.seek(0)


def ensure(target: Path, name: str, asset: Asset, sources: Path | None) -> None:
    if not name or Path(name).name != name or name == ".." or target.is_symlink():
        raise ValueError("unexpected asset path")
    try:
        if not stat.S_ISREG(target.lstat().st_mode):
            raise OSError("unexpected asset type")
        with target.open("rb") as cached:
            verify(cached, name, asset)
        return
    except (FileNotFoundError, ValueError):
        pass
    # Never fall back to the network when a local source was specified.
    # A cancelled download must not leave a partial file inside an executable snapshot.
    with tempfile.TemporaryDirectory(
        dir=target.parent.parent, prefix=".prepare-"
    ) as tmp:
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
            verify(stream, name, asset)
        stage.replace(target)
