"""Prepare the pinned, model-specific Transformers code and the BF16 checkpoint."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from modules.common.assets import Asset, ensure, models, verify

MANIFEST = Path(__file__).with_name("assets.json").read_bytes()
FILES: dict[str, Asset] = json.loads(MANIFEST)
# Transformers loads custom Python modules. Never trust an arbitrary directory on sys.path.
SNAPSHOT = "moss_" + hashlib.sha256(MANIFEST).hexdigest()


def snapshot() -> Path:
    folder = models() / SNAPSHOT
    if folder.is_symlink() or folder.parent.is_symlink():
        raise ValueError("unexpected model link")
    return folder


def check_snapshot(folder: Path) -> None:
    if {p.name for p in folder.iterdir()} != set(FILES):
        raise ValueError("unexpected model contents")
    for name, asset in FILES.items():
        path = folder / name
        if path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1:
            raise ValueError("unexpected model file")
        with path.open("rb") as stream:
            verify(stream, name, asset)


def prepare(sources: Path | None) -> None:
    folder = snapshot()
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    for name, asset in FILES.items():
        ensure(folder / name, name, asset, sources)
    check_snapshot(folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path)
    prepare(parser.parse_args().sources)
