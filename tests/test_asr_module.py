"""合成管道和替身 Worker：只验证 ASR 模块生命周期、接手和任务隔离。"""

import asyncio
import hashlib
import os
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, MagicMock, patch

from modules.asr import main as asr
from modules.asr.quality import Reason, WindowError
from modules.asr.worker import Worker
from modules.common import main
from modules.common.pcm import RATE
from tests.test_module import INPUT, REQUEST, SETTINGS, Peer


class AsrModuleTests(IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.scratch = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch.dict(os.environ, TENON_MODULE_CACHE=str(self.scratch)))
        self.peer = Peer(self.scratch)
        self.peer.resources["cache"] = str(self.scratch)
        self.factory = self.enterContext(patch.object(asr, "Worker", autospec=True))
        self.worker = self.factory.return_value
        self.worker.infer.return_value = []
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
        self.factory.assert_called_once_with()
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
        pcm, frames, start, scratch = self.worker.infer.await_args.args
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
        self.assertEqual((identity, version), ("eupho.audio.asr", "0.1.0"))
        await initialize({})
        self.worker.start.assert_awaited_once_with()
        with self.assertRaisesRegex(ValueError, "invalid-request"):
            await invoke(1, REQUEST)  # 环境音的设置快照不适用于 ASR。
        await run.await_args.kwargs["close"]()
        self.worker.close.assert_awaited_once_with()

    async def test_failed_start_is_cleaned_up(self) -> None:
        self.worker.start.side_effect = RuntimeError("startup")
        with self.assertRaises(RuntimeError):
            await self.module.initialize({})
        await self.module.close()
        self.worker.close.assert_awaited_once_with()
        self.worker.infer.assert_not_awaited()

    async def test_partial_success_uses_v4_receipt_and_never_reopens(self) -> None:
        await self.module.initialize({})
        service = Worker()
        self.worker.infer.side_effect = service.infer
        pcm = b"\1\2" * (RATE * 65)

        async def decode(*args: Any) -> int:
            args[3].write(pcm)
            return len(pcm) // 2

        valid = "[0][S01]ok[1]"
        bad = WindowError(Reason.TOKEN_LIMIT)
        for replies, expected in (
            ([valid, bad, valid], ["open", "emit", "emit", "complete"]),
            ([bad, "", bad], ["open", "complete"]),
            ([bad, bad, bad], ["open", "fail"]),
        ):
            self.peer.calls.clear()
            self.peer.create_pipe.reset_mock()
            request = AsyncMock(side_effect=replies)
            with (
                patch.object(main, "decode", decode),
                patch.object(service, "start", AsyncMock()),
                patch.object(service, "_request", request),
            ):
                with patch.dict(INPUT, ended_at="2026-01-01T00:01:05Z"):
                    await self.start("synthetic")
                await self.finish()
            self.assertEqual(request.await_count, 3)
            self.peer.create_pipe.assert_awaited_once()
            self.assertEqual([m for m, _ in self.peer.calls], expected)
            if expected[-1] == "complete":
                self.assertEqual(
                    self.peer.calls[-1][1],
                    {
                        "handle": "synthetic",
                        "size": 10,
                        "sha256": hashlib.sha256(b"0123456789").hexdigest(),
                    },
                )

    async def test_new_handle_after_inference_failure(self) -> None:
        await self.module.initialize({})
        record = {"data": {"text": "synthetic"}}
        self.worker.infer.side_effect = [RuntimeError("private"), [record]]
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
        self.factory.assert_called_once_with()
