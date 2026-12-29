"""Batch generation, PCM grouping and worker protocol without an accelerator."""

import asyncio
import io
import os
import socket
import struct
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock, MagicMock, patch

from modules.asr import processor, worker
from modules.asr.moss import Moss, Stops
from modules.asr.quality import Reason
from modules.common.pcm import RATE
from tests.asr_batch import edits


class BatchTests(TestCase):
    def test_per_row_stops_preserve_eos_and_never_decode_bad_prefixes(self) -> None:
        model = MagicMock()
        model.model.generation_config.eos_token_id = 0
        model.processor.tokenizer.decode.return_value = "ok"
        stops = Stops(
            model, 40, [bytes(32000), bytes(96000), bytes(96000), bytes(96000)]
        )
        ids = MagicMock()
        ids.shape = (4, 40 + 63)
        self.assertIs(stops(ids, None), False)
        ids.__getitem__.assert_not_called()
        ids.shape = (4, 40 + 128)
        rows = [
            list(range(1, 129)),
            [1, 0] + [99] * 126,
            [3] * 128,
            list(range(2, 130)),
        ]
        ids.__getitem__.return_value.tolist.return_value = rows
        self.assertIs(stops(ids, None), ids.new_tensor.return_value)
        ids.new_tensor.assert_called_once_with(
            [True, False, True, False], dtype=model.torch.bool
        )
        self.assertEqual(stops.finish(0, rows[0] + [0]), (None, "token_limit", 128))
        self.assertEqual(stops.finish(1, rows[1]), ("ok", None, 2))
        self.assertEqual(
            stops.finish(2, rows[2] + [0]), (None, "token_repetition", 128)
        )
        self.assertEqual(stops.finish(3, rows[3] + [7, 0, 99]), ("ok", None, 130))

    def test_experiment_bounds_and_word_edits(self) -> None:
        model = MagicMock()
        for invalid in ([], [b""], [b"x"], [bytes(960002)], [bytes(2)] * 17):
            with self.assertRaises(ValueError):
                Moss.transcribe_batch(model, invalid)
        self.assertEqual(edits(["a", "b"], []), 2)
        self.assertEqual(edits(["a", "b"], ["a", "c"]), 1)
        self.assertEqual(edits(["a"], ["b", "a"]), 1)

    def test_independent_non_checkpoint_budget_and_eos_on_limit(self) -> None:
        model = MagicMock()
        model.model.generation_config.eos_token_id = 0
        model.processor.tokenizer.decode.return_value = "yes"
        stops = Stops(model, 20, [bytes(65000), bytes(96000)])
        ids = MagicMock(shape=(2, 20 + 129))
        stops(ids, None)
        ids.new_tensor.assert_called_once_with([True, False], dtype=model.torch.bool)
        ids.__getitem__.assert_not_called()
        self.assertEqual(
            stops.finish(0, list(range(1, 129)) + [0, 7]), ("yes", None, 129)
        )
        self.assertEqual(
            stops.finish(0, list(range(1, 130)) + [0]), (None, "token_limit", 129)
        )


class BatchWorkerTests(IsolatedAsyncioTestCase):
    origin = datetime(2026, 1, 1, tzinfo=UTC)

    async def test_batch_boundaries_preserve_silence_and_window_positions(self) -> None:
        blocks = [bytes([i, 0]) * RATE for i in range(19)]
        plan = [(i * RATE, block) for i, block in enumerate(blocks)]
        calls: list[list[int]] = []

        async def recognize(clips: list[bytes]) -> list[str | Reason]:
            calls.append([clip[0] for clip in clips])
            return [
                Reason.TOKEN_LOOP if c[0] == 7 else f"[0][S01]{c[0]}[1]" for c in clips
            ]

        with patch.object(processor, "windows", return_value=plan):
            result = await processor.process(
                io.BytesIO(), 19 * RATE, self.origin, recognize
            )
        self.assertEqual(calls, [list(range(1, 16)), [16, 17, 18]])
        self.assertEqual(result.windows[0].status, "empty")
        self.assertEqual(result.windows[7].failure, Reason.TOKEN_LOOP)
        self.assertEqual(
            [r["data"]["text"] for r in result.records],
            [str(i) for i in range(1, 19) if i != 7],
        )
        self.assertEqual(result.records[6]["started_at"], "2026-01-01T00:00:08.000000Z")
        with patch.object(processor, "windows", return_value=plan[1:]):
            calls.clear()
            await processor.process(io.BytesIO(), 18 * RATE, self.origin, recognize)
            self.assertEqual(calls, [list(range(1, 17)), [17, 18]])

    async def test_crash_marks_only_submitted_batch_and_next_batch_continues(
        self,
    ) -> None:
        for fault, reason in (
            (EOFError(), Reason.INFERENCE),
            (TimeoutError(), Reason.TIMEOUT),
        ):
            service = worker.Worker(batch_size=2)
            request = AsyncMock(side_effect=[fault, ["[0][S01]tail[1]"]])
            with (
                patch.object(service, "start", AsyncMock()) as start,
                patch.object(service, "close", AsyncMock()) as close,
                patch.object(service, "_request", request),
            ):
                result = await service.infer(
                    io.BytesIO(b"\1\2" * (65 * RATE)),
                    65 * RATE,
                    self.origin,
                    Path.cwd(),
                    timedelta(seconds=65),
                )
            self.assertEqual([len(c.args[0]) for c in request.await_args_list], [2, 1])
            self.assertEqual(start.await_count, 2)
            close.assert_awaited_once()
            self.assertEqual([r["data"]["text"] for r in result.records], ["tail"])
            assert result.coverage is not None
            self.assertEqual(
                [g["reason"] for g in result.coverage["gaps"]], [reason.value] * 2
            )

    async def test_response_count_and_nonce_mismatch_abort_the_whole_task(self) -> None:
        first, second = b"a" * 16, b"b" * 16
        pack = struct.Struct("!16sI").pack
        for reply in (
            b"\1",
            b"\2" + pack(second, 1) + b"T",
            b"\2" + pack(first, 1) + b"T" + pack(first, 1) + b"T",
            b"\2" + pack(first, 262145),
        ):
            service = worker.Worker()
            client, peer = socket.socketpair()
            client.setblocking(False)
            service.channel = client
            with (
                peer,
                client,
                patch.object(service, "start", AsyncMock()),
                patch.object(
                    worker.secrets, "token_bytes", side_effect=[first, second]
                ),
                patch.object(
                    processor, "windows", return_value=[(0, b"\1\2"), (1, b"\3\4")]
                ),
                self.assertRaises(ValueError),
            ):
                peer.sendall(reply)
                await asyncio.wait_for(
                    service.infer(
                        io.BytesIO(),
                        RATE,
                        self.origin,
                        Path.cwd(),
                        timedelta(seconds=1),
                    ),
                    2,
                )
            self.assertIsNone(service.channel)

    async def test_real_socket_batch_with_one_failed_generation(self) -> None:
        with (
            TemporaryDirectory() as tmp,
            patch.dict(os.environ, TENON_MODULE_CACHE=tmp),
        ):
            root = Path(tmp)
            bin_dir = root / "npu-venv/bin"
            bin_dir.mkdir(parents=True)
            (bin_dir / "python").symlink_to(sys.executable)
            stub = root / "stub.py"
            stub.write_text(f"""import sys
sys.path.insert(0,{str(Path(__file__).resolve().parents[1])!r})
from modules.asr import worker, moss
from modules.asr.quality import Reason
class Model:
    def transcribe_batch(self, clips):
        assert len(clips) == 3
        return [moss.Generation("[0][S01]甲[1]",None,10),moss.Generation(None,Reason.TEXT_LOOP,128),moss.Generation("[0][S01]乙[1]",None,10)]
moss.Moss = Model
worker.run(int(sys.argv[1]),int(sys.argv[2]))
""")
            service = worker.Worker()
            with patch.object(worker, "__file__", str(stub)):
                try:
                    async with asyncio.timeout(5):
                        result = await service.infer(
                            io.BytesIO(b"\1\2" * (65 * RATE)),
                            65 * RATE,
                            self.origin,
                            root,
                            timedelta(seconds=65),
                        )
                    self.assertEqual(
                        [r["data"]["text"] for r in result.records], ["甲", "乙"]
                    )
                    assert result.coverage is not None
                    self.assertEqual(
                        result.coverage["gaps"],
                        [
                            {
                                "start_ms": 29940,
                                "end_ms": 59880,
                                "reason": "text_repetition",
                            }
                        ],
                    )
                finally:
                    await service.close()
