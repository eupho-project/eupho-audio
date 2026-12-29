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
from modules.asr.quality import Reason, WindowError, check_tokens
from modules.common.pcm import RATE, instant
from modules.common.result import InferenceResult

ORIGIN = datetime(2026, 1, 1, tzinfo=UTC)
SECOND = b"\x01\x02" * RATE


class SpeechTests(IsolatedAsyncioTestCase):
    async def test_record_shape_timing_and_oral_text(self) -> None:
        model = AsyncMock(
            return_value=["[0.00][S01]嗯。[0.15][0.18][S02]我，我想说，\nhello！[1.00]"]
        )
        result = await processor.process(io.BytesIO(SECOND), RATE, ORIGIN, model)
        rows = result.records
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
        model = AsyncMock(return_value=[""])
        result = await processor.process(
            io.BytesIO(bytes(2 * RATE)), RATE, ORIGIN, model
        )
        self.assertEqual(result.for_core(timedelta(seconds=1)), InferenceResult([]))
        self.assertEqual(result.windows[0].status, "empty")
        model.assert_not_called()
        pcm = bytes(2 * processor.WINDOW) + SECOND[:1600]
        rows = await processor.process(io.BytesIO(pcm), len(pcm) // 2, ORIGIN, model)
        self.assertEqual(
            rows.for_core(timedelta(milliseconds=30050)), InferenceResult([])
        )
        model.assert_awaited_once()
        assert model.await_args is not None
        self.assertTrue(model.await_args.args[0][0].endswith(SECOND[:1600]))

    async def test_failed_tail_and_limits_never_return_prefix(self) -> None:
        data = SECOND * 31
        model = AsyncMock(side_effect=[["[0][S01]ok[1]"], RuntimeError("interrupted")])
        with self.assertRaises(RuntimeError):
            await processor.process(
                io.BytesIO(data), len(data) // 2, ORIGIN, model, batch_size=1
            )
        for bad in (SECOND[:-1], SECOND + b"x"):
            with self.assertRaises(ValueError):
                await processor.process(
                    io.BytesIO(bad), RATE, ORIGIN, AsyncMock(return_value=[""])
                )
        for bound in ("MAX_RECORDS", "MAX_BYTES"):
            with patch.object(processor, bound, 0), self.assertRaises(ValueError):
                await processor.process(
                    io.BytesIO(SECOND),
                    RATE,
                    ORIGIN,
                    AsyncMock(return_value=["[0][S01]ok[1]"]),
                )

    async def test_middle_window_discarded_as_a_unit_without_retry(self) -> None:
        pcm = SECOND * 65
        model = AsyncMock(
            return_value=[
                "[0][S01]first[1]",
                "[0][S02]discard this too[1][1][S01]broken[99]",
                "[0][S03]last[1]",
            ]
        )
        result = await processor.process(io.BytesIO(pcm), len(pcm) // 2, ORIGIN, model)
        model.assert_awaited_once()
        assert model.await_args is not None
        self.assertEqual(b"".join(model.await_args.args[0]), pcm)
        self.assertEqual(
            [w.status for w in result.windows], ["success", "failed", "success"]
        )
        a, gap, b = result.windows
        self.assertEqual(gap.failure, Reason.TIMESTAMP)
        self.assertEqual((gap.start_frame, gap.end_frame), (a.end_frame, b.start_frame))
        rows = result.records
        self.assertEqual([r["data"]["text"] for r in rows], ["first", "last"])
        self.assertEqual(
            rows[1]["started_at"],
            instant(ORIGIN + timedelta(seconds=b.start_frame / RATE)),
        )

    async def test_failure_is_not_silence_and_success_can_be_empty(self) -> None:
        pcm = SECOND * 31
        model = AsyncMock(return_value=[Reason.TOKEN_LIMIT, ""])
        result = await processor.process(io.BytesIO(pcm), len(pcm) // 2, ORIGIN, model)
        self.assertEqual([w.status for w in result.windows], ["failed", "empty"])
        partial = result.for_core(timedelta(seconds=31))
        self.assertEqual(partial.records, [])
        self.assertIsNotNone(partial.coverage)
        model.assert_awaited_once()
        invalid = AsyncMock(return_value=["[0][S01]lost"] * 2)
        result = await processor.process(
            io.BytesIO(pcm), len(pcm) // 2, ORIGIN, invalid
        )
        self.assertEqual([w.failure for w in result.windows], [Reason.OUTPUT] * 2)
        with self.assertRaisesRegex(RuntimeError, "all ASR windows failed"):
            result.for_core(timedelta(seconds=31))
        invalid.assert_awaited_once()

    async def test_silent_success_and_partial_sample_tail(self) -> None:
        pcm = bytes(2 * processor.WINDOW) + SECOND + b"\1\2"
        model = AsyncMock(return_value=[Reason.INFERENCE])
        result = await processor.process(io.BytesIO(pcm), len(pcm) // 2, ORIGIN, model)
        model.assert_awaited_once()
        self.assertEqual([w.status for w in result.windows], ["empty", "failed"])
        partial = result.for_core(timedelta(milliseconds=31050))
        self.assertEqual(partial.records, [])
        self.assertEqual(
            partial.coverage,
            {
                "succeeded_units": 1,
                "failed_units": 1,
                "gaps": [
                    {"start_ms": 29940, "end_ms": 31001, "reason": "inference_error"}
                ],
                "gaps_truncated": False,
            },
        )

    def test_gap_bounds_and_counts_are_independent(self) -> None:
        # More windows than a real 31-minute recording permits, to exercise the cap.
        result = processor.Transcript(windows=[processor.Window(0, RATE, 0)])
        for i in range(1, 130):
            result.windows.append(
                processor.Window(i * RATE, (i + 1) * RATE, 0, Reason.TIMEOUT)
            )
            if i < 128:
                continue
            coverage = result.for_core(timedelta(seconds=i + 1)).coverage
            assert coverage is not None
            self.assertEqual(coverage["succeeded_units"], 1)
            self.assertEqual(coverage["failed_units"], i)
            self.assertIs(coverage["gaps_truncated"], i > 128)
            self.assertEqual(
                coverage["gaps"],
                [
                    {
                        "start_ms": n * 1000,
                        "end_ms": (n + 1) * 1000,
                        "reason": "timeout",
                    }
                    for n in range(1, 129)
                ],
            )
        # Outside the metadata interval: omit the gap, not the failed unit.
        self.assertEqual(
            result.for_core(timedelta(seconds=1)).coverage,
            {
                "succeeded_units": 1,
                "failed_units": 129,
                "gaps": [],
                "gaps_truncated": False,
            },
        )
        self.assertEqual(processor.MAX_UNITS, 2_147_483_647)
        with patch.object(processor, "MAX_UNITS", 128), self.assertRaises(ValueError):
            result.for_core(timedelta(seconds=130))

    def test_reason_codes_are_bounded_and_public(self) -> None:
        for reason in Reason:
            self.assertLessEqual(len(reason.value), 64)
            self.assertRegex(reason.value, r"^[a-z][a-z0-9]*([_-][a-z0-9]+)*\Z")

    def test_token_repetition_and_missing_eos(self) -> None:
        check_tokens([1, 1, 1, 0], 0, 4)
        for tokens, budget, reason in [
            ([1, 2, 3], 3, Reason.TOKEN_LIMIT),
            ([], 8, Reason.OUTPUT),
            ([1, 2], 8, Reason.OUTPUT),
            ([101] + list(range(1, 31)) * 5 + [0], 200, Reason.TOKEN_LOOP),
            ([3] * 130, 130, Reason.TOKEN_LOOP),
        ]:
            with self.assertRaises(WindowError) as error:
                check_tokens(tokens, 0, budget)
            self.assertEqual(error.exception.reason, reason)

    def test_eos_does_not_mask_structural_or_lexical_loops(self) -> None:
        empty = "".join(f"[{i}][S01][{i + 1}]" for i in range(16))
        repeated = "".join(
            f"[{i}][S01]This is a synthetic example![{i + 1}]" for i in range(6)
        )
        for raw, reason in [
            (empty, Reason.STRUCTURE_LOOP),
            ("[0][S01]对[1]" * 4, Reason.STRUCTURE_LOOP),
            (repeated, Reason.TEXT_LOOP),
        ]:
            with self.assertRaises(WindowError) as error:
                processor.parse(raw, SECOND * 20)
            self.assertEqual(error.exception.reason, reason)
        natural = "对对对。我，我，我明白了。嗯，好好好。"
        self.assertEqual(
            processor.parse(f"[0][S01]{natural}[1]", SECOND), [(0, RATE, natural)]
        )

    def test_empty_timed_span_does_not_drop_adjacent_speech(self) -> None:
        self.assertEqual(processor.parse("[0][S01] [0.9]", SECOND), [])
        self.assertEqual(
            processor.parse("[0][S01][0.1][0.12][S02]对。[0.3]", SECOND),
            [(1920, 4800, "对。")],
        )
        for malformed in ("[0][S01]", "[1][S01][0]", "[0][S01][5]"):
            with self.assertRaises(WindowError):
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
            with self.assertRaises(WindowError):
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
    async def test_local_timeout_or_lost_worker_does_not_retry_the_failed_window(
        self,
    ) -> None:
        data = SECOND * 31
        for fault, reason in (
            (TimeoutError(), Reason.TIMEOUT),
            (EOFError(), Reason.INFERENCE),
        ):
            service = worker.Worker()
            request = AsyncMock(side_effect=[fault, ["[0][S01]tail[1]"]])
            with (
                patch.object(service, "start", AsyncMock()) as start,
                patch.object(service, "close", AsyncMock()) as close,
                patch.object(service, "_request", request),
            ):
                result = await processor.process(
                    io.BytesIO(data),
                    len(data) // 2,
                    ORIGIN,
                    service.recognize_batch,
                    batch_size=1,
                )
            self.assertEqual(result.windows[0].failure, reason)
            self.assertEqual([row["data"]["text"] for row in result.records], ["tail"])
            self.assertEqual(request.await_count, 2)
            self.assertEqual(start.await_count, 2)
            close.assert_awaited_once()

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
s.sendall(b'MOSS/2\\n');h=struct.Struct('!16sI')
while count:=s.recv(1):
    assert count == bytes([1])
    k,n=h.unpack(s.recv(h.size,socket.MSG_WAITALL));data=s.recv(n,socket.MSG_WAITALL)
    if data[0]==2:k=bytes(16)
    if data[0]==3:time.sleep(20)
    reply=b'Ftoken_limit' if data[0]==4 else b'T'
    s.sendall(count+h.pack(k,len(reply))+reply)
""")
            with patch.object(worker, "__file__", str(stub)):
                service = worker.Worker()

                async def infer(data: bytes = SECOND) -> InferenceResult:
                    return await service.infer(
                        io.BytesIO(data), RATE, ORIGIN, root, timedelta(seconds=1)
                    )

                try:
                    await service.start()
                    child = service.child
                    assert child
                    with self.assertRaisesRegex(RuntimeError, "all ASR windows failed"):
                        await infer(b"\4" * len(SECOND))
                    self.assertIs(service.child, child)
                    for _ in range(2):
                        self.assertEqual(await infer(), InferenceResult([]))
                        self.assertIs(service.child, child)
                    with self.assertRaises(ValueError):
                        await infer(b"\2" * len(SECOND))
                    self.assertIsNotNone(child.returncode)
                    await service.start()
                    other = service.child
                    assert other
                    self.assertIsNot(child, other)
                    task = asyncio.create_task(infer(b"\3" * len(SECOND)))
                    await asyncio.sleep(0.05)
                    with self.assertRaises(RuntimeError):
                        await infer()
                    task.cancel()
                    async with asyncio.timeout(3):
                        while service.channel is not None:
                            await asyncio.sleep(0.01)
                        task.cancel()
                        with self.assertRaises(asyncio.CancelledError):
                            await task
                    self.assertIsNotNone(other.returncode)
                    self.assertEqual(await infer(), InferenceResult([]))
                    await service.close()
                    self.assertFalse(list(root.glob(".worker-*")))
                finally:
                    await service.close()
