"""合成管道和替身 Worker：只验证 ASR 模块生命周期、接手和任务隔离。"""

import asyncio
import hashlib
import os
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, MagicMock, patch

from modules.asr import main as asr
from modules.asr.quality import Reason
from modules.asr.worker import Worker
from modules.common import main
from modules.common.pcm import RATE
from modules.common.result import InferenceResult
from tests.test_module import INPUT, REQUEST, SETTINGS, Peer


class AsrModuleTests(IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.scratch = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch.dict(os.environ, TENON_MODULE_CACHE=str(self.scratch)))
        self.peer = Peer(self.scratch, "4.1")
        self.peer.resources["cache"] = str(self.scratch)
        self.factory = self.enterContext(patch.object(asr, "Worker", autospec=True))
        self.worker = self.factory.return_value
        self.worker.infer.return_value = InferenceResult([])
        self.enterContext(
            patch.object(main, "decode", AsyncMock(return_value=2 * RATE))
        )
        self.module = asr.Processor(self.peer)
        self.addAsyncCleanup(self.module.close)

    async def start(self, handle: str) -> None:
        self.peer.handle = handle
        self.peer.pipe.read.side_effect = [b"0123456789", b""]
        args = {"handle": handle, "input": INPUT}
        reply = await self.module.invoke(1, REQUEST | {"arguments": args})
        self.assertEqual(reply, {"accepted": True})

    async def finish(self) -> None:
        assert self.module.job
        await asyncio.wait_for(self.module.job, 2)

    async def test_no_settings_and_explicit_worker_lifetime(self) -> None:
        self.factory.assert_not_called()
        await self.module.initialize({})
        self.factory.assert_called_once_with(batch_size=16)
        self.worker.start.assert_awaited_once_with()
        describe = REQUEST | {"method": "describe", "arguments": {}}
        self.assertNotIn("settings", await self.module.invoke(1, describe))
        invalid: tuple[object, ...] = (None, {}, SETTINGS)
        for value in invalid:
            args = {"handle": "test-task", "input": INPUT, "settings": value}
            with self.assertRaises(ValueError):
                await self.module.invoke(1, REQUEST | {"arguments": args})
        self.peer.create_pipe.assert_not_awaited()
        await self.start("test-task")
        await self.finish()
        self.worker.infer.assert_awaited_once()
        pcm, frames, start, scratch, span = self.worker.infer.await_args.args
        self.assertEqual(span, timedelta(seconds=2))
        self.assertTrue(pcm.closed)
        self.assertEqual(frames, 2 * RATE)
        self.assertEqual(start, datetime.fromisoformat(INPUT["started_at"]))
        self.assertEqual(scratch, self.scratch)
        self.assertEqual(self.worker.infer.await_args.kwargs, {})
        self.worker.close.assert_not_awaited()
        await self.module.close()
        self.worker.close.assert_awaited_once_with()

    async def test_sdk_callbacks_use_asr_identity_and_lifecycle(self) -> None:
        sdk = MagicMock()
        sdk.Session.stdio = AsyncMock(return_value=self.peer)
        sdk.ServiceError = ValueError
        run = AsyncMock()
        with (
            patch.object(main, "import_module", return_value=sdk),
            patch.object(self.peer, "run", run, create=True),
        ):
            await asr.main()
        self.factory.assert_not_called()
        assert run.await_args is not None
        identity, version, initialize, invoke = run.await_args.args
        self.assertEqual((identity, version), ("eupho.audio.asr", "0.2.0"))
        await initialize({})
        self.worker.start.assert_awaited_once_with()
        with self.assertRaisesRegex(ValueError, "invalid-request"):
            await invoke(1, REQUEST)  # 环境音的设置快照不适用于 ASR。
        await run.await_args.kwargs["close"]()
        self.worker.close.assert_awaited_once_with()

    async def test_static_npu_and_batch_size(self) -> None:
        for size in (1, 2, 4, 7, 8, 16):
            with self.subTest(size=size):
                module = asr.Processor(self.peer)
                config = {"batch_size": size, "device": "npu"}
                await module.initialize(config)
                self.factory.assert_called_with(batch_size=size)
                self.assertEqual(config, {"batch_size": size, "device": "npu"})
                for key, value in config.items():
                    with self.assertRaises(ValueError):
                        module.inference({key: value})
                await module.close()

    async def test_invalid_deployment_never_starts_model(self) -> None:
        invalid: tuple[object, ...] = (True, False, 0, -1, 17, 2.0, "16", None)
        for value in invalid:
            with (
                self.subTest(size=value),
                self.assertRaisesRegex(ValueError, "batch_size"),
            ):
                await self.module.initialize({"batch_size": value})
        for device in ("cpu", "cuda", "npu:0", "NPU", "", True, None):
            with (
                self.subTest(device=device),
                self.assertRaisesRegex(ValueError, "device"),
            ):
                await self.module.initialize({"device": device})
        self.factory.assert_not_called()

    async def test_ambient_cpu_threads_are_not_asr_configuration(self) -> None:
        with self.assertRaisesRegex(ValueError, "invalid deployment"):
            await self.module.initialize({"cpu_threads": 1})
        self.factory.assert_not_called()

    async def test_requires_41_even_for_ordinary_success(self) -> None:
        self.peer.context_version = "4.0"
        with self.assertRaisesRegex(ValueError, "invalid deployment"):
            await self.module.initialize({})
        self.factory.assert_not_called()
        self.peer.context_version = "4.1"
        await self.module.initialize({})
        self.peer.context_version = "4.0"
        with self.assertRaisesRegex(ValueError, "invalid caller or binding"):
            await self.start("no-downgrade")
        self.peer.create_pipe.assert_not_awaited()

    async def test_failed_start_is_cleaned_up(self) -> None:
        self.worker.start.side_effect = RuntimeError("startup")
        with self.assertRaises(RuntimeError):
            await self.module.initialize({})
        await self.module.close()
        self.worker.close.assert_awaited_once_with()
        self.worker.infer.assert_not_awaited()

    async def run_windows(self, replies: list[str | Reason | ValueError]) -> list[str]:
        service = Worker()
        self.worker.infer.side_effect = service.infer
        pcm = b"\1\2" * (RATE * 65)

        async def decode(*args: Any) -> int:
            args[3].write(pcm)
            return len(pcm) // 2

        self.peer.calls.clear()
        self.peer.create_pipe.reset_mock()
        error = next((v for v in replies if isinstance(v, ValueError)), None)
        request = AsyncMock(return_value=replies, side_effect=error)
        with (
            patch.object(main, "decode", decode),
            patch.object(service, "start", AsyncMock()),
            patch.object(service, "_request", request),
            patch.dict(INPUT, ended_at="2026-01-01T00:01:04.987001Z"),
        ):
            await self.start("synthetic")
            await self.finish()
        request.assert_awaited_once()
        assert request.await_args is not None
        self.assertEqual(len(request.await_args.args[0]), len(replies))
        self.peer.create_pipe.assert_awaited_once()
        return [m for m, _ in self.peer.calls]

    async def test_window_outcomes_and_exact_receipts(self) -> None:
        await self.module.initialize({})
        valid = "[0][S01]ok[1]"
        bad = Reason.TOKEN_LIMIT
        receipt = {
            "handle": "synthetic",
            "size": 10,
            "sha256": hashlib.sha256(b"0123456789").hexdigest(),
        }
        self.assertEqual(
            await self.run_windows([valid, bad, valid]),
            ["open", "emit", "emit", "complete"],
        )
        self.assertEqual(
            self.peer.calls[-1][1],
            receipt
            | {
                "coverage": {
                    "succeeded_units": 2,
                    "failed_units": 1,
                    "gaps": [
                        {"start_ms": 29940, "end_ms": 59880, "reason": "token_limit"}
                    ],
                    "gaps_truncated": False,
                }
            },
        )
        self.assertEqual(
            await self.run_windows([bad, "", "private"]), ["open", "complete"]
        )
        self.assertEqual(
            self.peer.calls[-1][1],
            receipt
            | {
                "coverage": {
                    "succeeded_units": 1,
                    "failed_units": 2,
                    "gaps": [
                        {"start_ms": 0, "end_ms": 29940, "reason": "token_limit"},
                        {
                            "start_ms": 59880,
                            "end_ms": 64988,
                            "reason": "invalid_output",
                        },
                    ],
                    "gaps_truncated": False,
                }
            },
        )
        self.assertEqual(await self.run_windows([bad, bad, bad]), ["open", "fail"])
        self.assertEqual(
            self.peer.calls[-1][1],
            {"handle": "synthetic", "reason": "processor-failed"},
        )
        self.assertEqual(
            await self.run_windows(["", valid, ""]), ["open", "emit", "complete"]
        )
        self.assertEqual(self.peer.calls[-1][1], receipt)

    async def test_partial_does_not_relax_receipts_or_worker_protocol(self) -> None:
        await self.module.initialize({})
        valid = "[0][S01]ok[1]"
        bad = Reason.TOKEN_LIMIT
        self.peer.bad_ack = "complete"
        self.assertEqual(
            await self.run_windows([valid, bad, ""]), ["open", "emit", "complete"]
        )
        self.assertIn("coverage", self.peer.calls[-1][1])
        self.peer.bad_ack = "emit"
        self.assertEqual(
            await self.run_windows([valid, bad, valid]), ["open", "emit", "fail"]
        )
        self.peer.bad_ack = ""
        self.assertEqual(
            await self.run_windows([valid, bad, ValueError("private")]),
            ["open", "fail"],
        )
        self.assertNotIn("private", repr(self.peer.calls))

    async def test_new_handle_after_inference_failure(self) -> None:
        await self.module.initialize({})
        record = {"data": {"text": "synthetic"}}
        self.worker.infer.side_effect = [
            RuntimeError("private"),
            InferenceResult([record]),
        ]
        for handle in ("first", "second"):
            await self.start(handle)
            await self.finish()
        self.assertEqual(
            [(m, a["handle"]) for m, a in self.peer.calls],
            [
                ("open", "first"),
                ("fail", "first"),
                ("open", "second"),
                ("emit", "second"),
                ("complete", "second"),
            ],
        )
        self.assertNotIn("private", repr(self.peer.calls))
        self.assertEqual(self.peer.calls[3][1]["record"], record)
        first, second = self.worker.infer.await_args_list
        self.assertIsNot(first.args[0], second.args[0])
        self.worker.start.assert_awaited_once_with()
        self.worker.close.assert_not_awaited()

    async def test_rebind_waits_for_cancellation_before_reuse(self) -> None:
        await self.module.initialize({})
        entered, cancelled = asyncio.Event(), asyncio.Event()

        async def wait(*_: Any) -> None:
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

        self.worker.infer.side_effect = wait
        await self.start("first")
        await asyncio.wait_for(entered.wait(), 2)
        args = {"handle": "second", "input": INPUT}
        with self.assertRaises(RuntimeError):
            await self.module.invoke(2, REQUEST | {"arguments": args})
        self.peer.binding = "binding-2"
        self.peer.changed.set()
        await self.finish()
        self.assertTrue(cancelled.is_set())
        self.worker.infer.side_effect = None
        await self.start("second")
        await self.finish()
        self.assertEqual(
            [(m, a["handle"]) for m, a in self.peer.calls],
            [("open", "first"), ("open", "second"), ("complete", "second")],
        )
        self.peer.create_pipe.assert_awaited_with("binding-2", "receive")
        self.assertEqual(self.worker.infer.await_count, 2)
        self.factory.assert_called_once_with(batch_size=16)
