"""不依赖 PyTorch 或真实权重的模型边界回归。"""

import hashlib
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import MagicMock, patch

from modules.ambient import panns
from modules.ambient.prepare import FILES, LABELS, WEIGHTS, asset_path, prepare
from modules.ambient.processor import STEP, TICK, process


def table() -> bytes:
    rows = [f'{i},/test/{i},"Label, {i}"' for i in range(527)]
    return ("index,mid,display_name\n" + "\n".join(rows)).encode()


class AssetTests(TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(TemporaryDirectory()))
        files = {LABELS: table(), WEIGHTS: b"synthetic checkpoint"}
        self.sources = self.root / "inputs"
        self.sources.mkdir()
        for name, content in files.items():
            (self.sources / name).write_bytes(content)
            self.enterContext(
                patch.dict(
                    FILES[name],
                    size=len(content),
                    sha256=hashlib.sha256(content).hexdigest(),
                )
            )
        self.cache = self.root / "models"
        prepare(self.cache, self.sources)

    def test_require_exact_column_order_and_unique_ids(self) -> None:
        data = table()
        self.assertEqual(panns.labels_from_csv(data)["/test/526"], "Label, 526")
        for malformed in (
            data.replace(b"index,", b"name,"),
            data.replace(b"1,/test/1,", b"0,/test/1,"),
            data.replace(b"/test/1,", b"/test/0,"),
            data.rsplit(b"\n", 1)[0],
        ):
            with self.assertRaises(ValueError):
                panns.labels_from_csv(malformed)

    def test_seed_reuse_and_repair_without_network(self) -> None:
        target = asset_path(self.cache, WEIGHTS)
        initial = target.stat()
        with patch("urllib.request.urlopen", side_effect=AssertionError):
            prepare(self.cache)
            self.assertEqual(target.stat().st_mtime_ns, initial.st_mtime_ns)
            target.write_bytes(b"damaged")
            prepare(self.cache, self.sources)
            self.assertEqual(target.read_bytes(), (self.sources / WEIGHTS).read_bytes())
            (self.sources / WEIGHTS).write_bytes(b"short")
            with self.assertRaisesRegex(ValueError, "size"):
                prepare(self.root / "fresh", self.sources)
            self.assertFalse(asset_path(self.root / "fresh", WEIGHTS).exists())

    def test_only_changed_digest_downloads_and_failed_update_keeps_old(self) -> None:
        old = asset_path(self.cache, WEIGHTS)
        content = b"next checkpoint"
        with patch.dict(
            FILES[WEIGHTS],
            size=len(content),
            sha256=hashlib.sha256(content).hexdigest(),
        ):
            new = asset_path(self.cache, WEIGHTS)
            for body in (b"x", bytes(len(content)), content + b"x"):
                with (
                    patch("urllib.request.urlopen", return_value=BytesIO(body)),
                    self.assertRaises(ValueError),
                ):
                    prepare(self.cache)
                self.assertFalse(new.exists())
            with patch(
                "urllib.request.urlopen", return_value=BytesIO(content)
            ) as fetch:
                prepare(self.cache)
                prepare(self.cache)
                fetch.assert_called_once()
                self.assertEqual(fetch.call_args.args[0], FILES[WEIGHTS]["url"])
            self.assertEqual(new.read_bytes(), content)
            self.assertEqual(old.read_bytes(), b"synthetic checkpoint")

    def test_interrupted_transfer_and_symlinks_fail_closed(self) -> None:
        fresh = self.root / "fresh"
        broken = MagicMock()
        broken.__enter__.return_value.read.side_effect = [b"part", ConnectionError()]
        with (
            patch("urllib.request.urlopen", return_value=broken),
            self.assertRaises(ConnectionError),
        ):
            prepare(fresh)
        self.assertEqual(list(fresh.iterdir()), [])
        asset_path(fresh, LABELS).symlink_to(self.sources / LABELS)
        with self.assertRaises(ValueError):
            prepare(fresh, self.sources)

    def test_tampering_never_reaches_torch(self) -> None:
        with patch.object(panns, "import_module", side_effect=AssertionError):
            for name in FILES:
                path = asset_path(self.cache, name)
                original = path.read_bytes()
                path.write_bytes(bytes(len(original)))
                with (
                    self.assertRaisesRegex(ValueError, "digest"),
                    panns.session(self.cache),
                ):
                    self.fail("bad asset accepted")
                path.write_bytes(original)
            asset_path(self.cache, WEIGHTS).unlink()
            with self.assertRaises(FileNotFoundError), panns.session(self.cache):
                self.fail("missing weights accepted")

    def test_one_load_per_recording_and_bounded_tail(self) -> None:
        windows: list[int] = []

        def infer(pcm: bytes) -> MagicMock:
            samples = len(pcm) // 2
            windows.append(samples)
            matrix = MagicMock(shape=(samples // TICK + 1, 527))
            ticks = 3000 if samples == STEP else 20

            def crop(cut: slice) -> MagicMock:
                self.assertEqual(cut, slice(ticks))
                return matrix

            matrix.__getitem__.side_effect = crop
            matrix.transpose.return_value.tolist.return_value = [
                [0.0] * ticks
            ] * 526 + [[0.8] * ticks]
            return matrix

        start = datetime(2026, 1, 1, tzinfo=UTC)
        settings = {
            "threshold": 0.5,
            "minimum_duration_ms": 200,
            "category_filter": "all",
        }
        with patch.object(panns, "_load", return_value=infer) as load:
            for tail in (3199, 3200):
                frames = STEP + tail
                rows = process(
                    BytesIO(bytes(2 * frames)),
                    frames,
                    start,
                    settings,
                    panns.session(self.cache),
                )
                self.assertEqual(len(rows), 1 + int(tail == 3200))
                self.assertEqual(rows[0]["data"]["class_id"], "/test/526")
            self.assertEqual(load.call_count, 2)
        self.assertEqual(windows, [STEP, 5120, STEP, 5120])

    def test_bad_grid_and_closed_session(self) -> None:
        with patch.object(panns, "_load") as load:
            with panns.session(self.cache) as model:
                for body in (b"", b"x", bytes(2 * STEP + 2)):
                    with self.assertRaisesRegex(ValueError, "window"):
                        model.score(body)
                for shape in ((32, 527), (33, 526), (33, 528)):
                    load.return_value.return_value.shape = shape
                    with self.assertRaisesRegex(ValueError, "grid"):
                        model.score(bytes(6400))
            with self.assertRaisesRegex(RuntimeError, "closed"):
                model.score(bytes(6400))
