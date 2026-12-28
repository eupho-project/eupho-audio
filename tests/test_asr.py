"""Small synthetic PCM and scripted generations. No model, NPU or user data."""

import asyncio
import hashlib
import io
import json
import os
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock, patch

from modules.asr import prepare, processor, worker
from modules.common.pcm import RATE, duration, instant

ORIGIN = datetime(2026, 1, 1, tzinfo=UTC)
SECOND = b"\x01\x02" * RATE


class SpeechTests(IsolatedAsyncioTestCase):
    async def test_record_shape_timing_and_oral_text(self) -> None:
        model = AsyncMock(
            return_value="[0.00][S01]嗯。[0.15][0.18][S02]我，我想说，\nhello！[1.00]"
        )
        rows = await processor.process(io.BytesIO(SECOND), RATE, ORIGIN, model)
        self.assertEqual(
            [r["data"]["text"] for r in rows], ["嗯。", "我，我想说，\nhello！"]
        )
        self.assertEqual(
            rows[0]["ended_at"], instant(ORIGIN + timedelta(milliseconds=150))
        )
        self.assertEqual(
            rows[1]["started_at"], instant(ORIGIN + timedelta(milliseconds=180))
        )
        for row in rows:
            self.assertEqual(
                (row["type"], row["format"], row["evidence"]),
                ("speech", "eupho_audio.speech.v1", "inferred"),
            )
            self.assertEqual(row["data"]["speaker"], {})
            self.assertEqual(row["data"]["model_version"], processor.MODEL)
            self.assertNotIn("[S", json.dumps(row))

    async def test_silence_and_tail(self) -> None:
        model = AsyncMock(return_value="")
        self.assertEqual(
            await processor.process(io.BytesIO(bytes(2 * RATE)), RATE, ORIGIN, model),
            [],
        )
        model.assert_not_called()
        pcm = bytes(2 * processor.WINDOW) + SECOND[:1600]
        rows = await processor.process(io.BytesIO(pcm), len(pcm) // 2, ORIGIN, model)
        self.assertEqual(rows, [])
        model.assert_awaited_once()
        assert model.await_args is not None
        self.assertTrue(model.await_args.args[0].endswith(SECOND[:1600]))

    async def test_failed_tail_and_limits_never_return_prefix(self) -> None:
        data = SECOND * 31
        model = AsyncMock(side_effect=["[0][S01]ok[1]", RuntimeError("interrupted")])
        with self.assertRaises(RuntimeError):
            await processor.process(io.BytesIO(data), len(data) // 2, ORIGIN, model)
        for bad in (SECOND[:-1], SECOND + b"x"):
            with self.assertRaises(ValueError):
                await processor.process(
                    io.BytesIO(bad), RATE, ORIGIN, AsyncMock(return_value="")
                )
        for bound in ("MAX_RECORDS", "MAX_BYTES"):
            with patch.object(processor, bound, 0), self.assertRaises(ValueError):
                await processor.process(
                    io.BytesIO(SECOND),
                    RATE,
                    ORIGIN,
                    AsyncMock(return_value="[0][S01]ok[1]"),
                )

    async def test_incomplete_generation_is_recomputed_from_pcm_or_fails(self) -> None:
        model = AsyncMock(side_effect=["[0][S01]lost", "[0][S01]a[1]", "[0][S01]b[1]"])
        rows = await processor.process(io.BytesIO(SECOND * 2), RATE * 2, ORIGIN, model)
        self.assertEqual([r["data"]["text"] for r in rows], ["a", "b"])
        self.assertEqual(rows[1]["started_at"], instant(ORIGIN + duration(RATE)))
        invalid = AsyncMock(return_value="[0][S01]lost")
        with self.assertRaises(processor.Incomplete):
            await processor.process(io.BytesIO(SECOND), RATE, ORIGIN, invalid)
        invalid.assert_awaited_once()

    def test_empty_timed_span_does_not_drop_adjacent_speech(self) -> None:
        self.assertEqual(processor.parse("[0][S01] [0.9]", SECOND), [])
        self.assertEqual(
            processor.parse("[0][S01][0.1][0.12][S02]对。[0.3]", SECOND),
            [(1920, 4800, "对。")],
        )
        for malformed in ("[0][S01]", "[1][S01][0]", "[0][S01][5]"):
            with self.assertRaises(processor.Incomplete):
                processor.parse(malformed, SECOND)

    def test_pause_not_character_interpolation(self) -> None:
        pcm = SECOND[:6400] + bytes(6400) + SECOND[:19200]
        text = "[0][S22]很长很长的前半句话。嗯？[1]"
        self.assertEqual(
            processor.parse(text, pcm),
            [(0, 4800, "很长很长的前半句话。"), (4800, 16000, "嗯？")],
        )
        self.assertEqual(
            processor.parse(text, SECOND), [(0, 16000, "很长很长的前半句话。嗯？")]
        )
        for invalid in [
            "empty",
            "[0][S01]x[0]",
            "[0][S01]x[2]",
            "[0][S01]x[S02]y[1]",
            "[0][S01]a[1]truncated",
            "[0][S01]甲[0.4][0.5]乙[1]",
        ]:
            with self.assertRaises(processor.Incomplete):
                processor.parse(invalid, SECOND)

    def test_half_hour_windows_cover_each_sample_once(self) -> None:
        frames = RATE * 1800 + 1
        pcm = io.BytesIO(bytes(2 * frames))
        cursor = 0
        for offset, window in processor.windows(pcm, frames):
            self.assertEqual(offset, cursor)
            self.assertTrue(2 * RATE <= len(window) <= 2 * processor.WINDOW)
            cursor += len(window) // 2
        self.assertEqual(cursor, frames)


class SnapshotTests(TestCase):
    def test_all_files_pinned_and_extra_code_rejected(self) -> None:
        self.assertEqual(len(prepare.FILES), 16)
        self.assertEqual(
            len({a["url"].split("/")[-2] for a in prepare.FILES.values()}), 1
        )
        with (
            TemporaryDirectory() as tmp,
            patch.dict(os.environ, TENON_MODULE_CACHE=tmp),
        ):
            root = Path(tmp)
            source = root / "input"
            source.mkdir()
            data = b"model fixture"
            (source / "config.json").write_bytes(data)
            pins = {
                "config.json": {
                    "size": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "url": "https://example.invalid/no",
                }
            }
            with (
                patch.dict(prepare.FILES, pins, clear=True),
                patch("urllib.request.urlopen", side_effect=AssertionError),
            ):
                prepare.prepare(source)
                folder = prepare.snapshot()
                prepare.check_snapshot(folder)
                (folder / "config.json").write_bytes(b"wrong")
                with self.assertRaises(ValueError):
                    prepare.check_snapshot(folder)
                prepare.prepare(source)
                (folder / "extra.py").touch()
                with self.assertRaises(ValueError):
                    prepare.check_snapshot(folder)


class WorkerTests(IsolatedAsyncioTestCase):
    async def test_worker_reuse_wrong_reply_and_cancellation(self) -> None:
        with (
            TemporaryDirectory() as tmp,
            patch.dict(os.environ, TENON_MODULE_CACHE=tmp),
        ):
            root = Path(tmp)
            bin_dir = root / "npu-venv/bin"
            bin_dir.mkdir(parents=True)
            (bin_dir / "python").symlink_to(sys.executable)
            stub = root / "stub.py"
            stub.write_text("""import socket,struct,sys,time
s=socket.socket(fileno=int(sys.argv[1]))
s.sendall(b'MOSS/1\\n');h=struct.Struct('!16sI')
while header:=s.recv(h.size,socket.MSG_WAITALL):
    k,n=h.unpack(header);data=s.recv(n,socket.MSG_WAITALL)
    if data[0]==2:k=bytes(16)
    if data[0]==3:time.sleep(20)
    s.sendall(h.pack(k,1)+b'T')
""")
            with patch.object(worker, "__file__", str(stub)):
                service = worker.Worker()
                try:
                    await service.start()
                    child = service.child
                    assert child
                    for _ in range(2):
                        self.assertEqual(
                            await service.infer(io.BytesIO(SECOND), RATE, ORIGIN, root),
                            [],
                        )
                        self.assertIs(service.child, child)
                    with self.assertRaises(ValueError):
                        await service.infer(
                            io.BytesIO(b"\2" * len(SECOND)), RATE, ORIGIN, root
                        )
                    self.assertIsNotNone(child.returncode)
                    await service.start()
                    other = service.child
                    assert other
                    self.assertIsNot(child, other)
                    task = asyncio.create_task(
                        service.infer(
                            io.BytesIO(b"\3" * len(SECOND)), RATE, ORIGIN, root
                        )
                    )
                    await asyncio.sleep(0.05)
                    with self.assertRaises(RuntimeError):
                        await service.infer(io.BytesIO(SECOND), RATE, ORIGIN, root)
                    task.cancel()
                    async with asyncio.timeout(3):
                        while service.channel is not None:
                            await asyncio.sleep(0.01)
                        task.cancel()
                        with self.assertRaises(asyncio.CancelledError):
                            await task
                    self.assertIsNotNone(other.returncode)
                    self.assertEqual(
                        await service.infer(io.BytesIO(SECOND), RATE, ORIGIN, root), []
                    )
                    await service.close()
                    self.assertFalse(list(root.glob(".worker-*")))
                finally:
                    await service.close()
