"""公开任务协议边界；不安装 SDK、模型或数据库。"""

import asyncio
import hashlib
import os
import tomllib
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from typing import Any
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, MagicMock, patch

from modules.ambient import main as ambient
from modules.ambient import worker
from modules.common import main
from modules.common.decoder import InvalidAudio
from modules.common.pcm import MAX_INPUT, RATE

SETTINGS = {"threshold": 0.5, "minimum_duration_ms": 200, "category_filter": "all"}
INPUT: main.Frame = {
    "type": "audio",
    "format": None,
    "media_type": "audio/wav",
    "file_size_bytes": 10,
    "started_at": "2026-01-01T00:00:00Z",
    "ended_at": "2026-01-01T00:00:02Z",
    "timezone": "UTC",
}
START = {"handle": "test-task", "input": INPUT, "settings": SETTINGS}
REQUEST = {
    "service": "eupho.processor",
    "version": "2.0",
    "caller": {"module": "eupho.core.main", "instance": "r1"},
    "method": "start",
    "arguments": START,
}


class Peer:
    def __init__(self, scratch: Path, context_version: str = "4.0") -> None:
        self.context_version = context_version
        self.resources = {"runtime": str(scratch)}
        self.binding = "binding-1"
        self.handle = "test-task"
        self.changed = asyncio.Event()
        self.calls: list[tuple[str, main.Frame]] = []
        self.bad_ack = ""
        self.open_reply: main.Frame = {"size": 10}
        self.pipe = MagicMock(pipe_id="opaque-pipe-id")
        self.pipe.read = AsyncMock(side_effect=[b"0123", b"456789", b""])
        self.create_pipe = AsyncMock(return_value=self.pipe)
        self.cancel_pipe = AsyncMock()

    def select(self, service: str, provider: str, version: str) -> str | None:
        if (service, provider, version) == (
            "eupho.task_context",
            "eupho.core.main",
            self.context_version,
        ):
            return self.binding
        return None

    async def call(self, binding: str, method: str, args: main.Frame) -> main.Frame:
        if binding != self.binding or args["handle"] != self.handle:
            raise AssertionError("transferred handle")
        self.calls.append((method, args))
        if method == self.bad_ack:
            return {"received": 1}
        if method == "open":
            return self.open_reply
        return {"received": True}


class ModuleTests(IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.scratch = Path(self.enterContext(TemporaryDirectory(dir="/var/tmp")))
        self.peer = Peer(self.scratch)
        self.module = ambient.Processor(self.peer)
        self.addAsyncCleanup(self.module.close)
        self.digest = hashlib.sha256(b"0123456789").hexdigest()
        self.decode = self.enterContext(
            patch.object(main, "decode", AsyncMock(return_value=2 * RATE))
        )
        self.model = self.enterContext(
            patch.object(ambient, "infer", AsyncMock(return_value=[]))
        )

    async def asyncSetUp(self) -> None:
        self.peer.resources["cache"] = str(self.scratch)
        self.enterContext(patch.dict(os.environ, TENON_MODULE_CACHE=str(self.scratch)))
        await self.module.initialize({})

    async def execute(self, args: main.Frame = START) -> list[str]:
        self.assertEqual(
            await self.module.invoke(1, REQUEST | {"arguments": args}),
            {"accepted": True},
        )
        self.assertEqual(self.peer.calls, [])
        assert self.module.job
        await asyncio.wait_for(self.module.job, 3)
        return [method for method, _ in self.peer.calls]

    async def test_static_cpu_threads_follow_affinity_and_reach_only_worker(
        self,
    ) -> None:
        stub = self.scratch / "env.py"
        stub.write_text("""import json, os, sys
_, _, settings = json.load(sys.stdin)
print(json.dumps([{'omp': os.environ['OMP_NUM_THREADS'], 'settings': settings}]))
""")
        for cores, config, expected in (
            (4, {}, 4),
            (192, {}, 16),
            (32, {"cpu_threads": 1}, 1),
            (32, {"cpu_threads": 32}, 32),
        ):
            with (
                self.subTest(cores=cores, config=config),
                patch.object(os, "sched_getaffinity", return_value=set(range(cores))),
                patch.dict(os.environ, OMP_NUM_THREADS="99"),
                patch.object(worker, "__file__", str(stub)),
                patch.object(ambient, "infer", worker.infer),
            ):
                module = ambient.Processor(self.peer)
                snapshot = config.copy()
                await module.initialize(snapshot)
                self.assertEqual(snapshot, config)
                snapshot["cpu_threads"] = 2
                self.assertNotIn(
                    "cpu_threads", module.description["settings"]["properties"]
                )
                run = module.inference({"settings": SETTINGS})
                with TemporaryFile(dir=self.scratch) as pcm:
                    result = await run(
                        pcm,
                        RATE,
                        datetime.fromisoformat(INPUT["started_at"]),
                        self.scratch,
                        timedelta(seconds=1),
                    )
                self.assertEqual(
                    result.records, [{"omp": str(expected), "settings": SETTINGS}]
                )
                self.assertEqual(os.environ["OMP_NUM_THREADS"], "99")
                await module.close()

    async def test_static_device_is_cpu_only_and_not_a_personal_setting(self) -> None:
        module = ambient.Processor(self.peer)
        config = {"device": "cpu", "cpu_threads": 1}
        await module.initialize(config)
        self.assertEqual(module.cpu_threads, 1)
        self.assertEqual(config, {"device": "cpu", "cpu_threads": 1})
        self.assertNotIn("device", module.description["settings"]["properties"])
        with self.assertRaises(ValueError):
            module.inference({"settings": SETTINGS | {"device": "cpu"}})
        await module.close()
        for device in ("npu", "cuda", "cpu:0", "CPU", "", False, None):
            with (
                self.subTest(device=device),
                self.assertRaisesRegex(ValueError, "device"),
            ):
                await ambient.Processor(self.peer).initialize({"device": device})
        with self.assertRaisesRegex(ValueError, "invalid deployment"):
            await ambient.Processor(self.peer).initialize({"batch_size": 16})

    async def test_invalid_deployment_rejected_before_admission(self) -> None:
        with patch.object(os, "sched_getaffinity", return_value={1, 3}):
            invalid: tuple[object, ...] = (
                0,
                -1,
                3,
                True,
                False,
                1.0,
                "1",
                None,
                [],
                {},
            )
            for value in invalid:
                module = ambient.Processor(self.peer)
                with (
                    self.subTest(value=value),
                    self.assertRaisesRegex(ValueError, "cpu_threads"),
                ):
                    await module.initialize({"cpu_threads": value})
                with self.assertRaisesRegex(RuntimeError, "not initialized"):
                    module.inference({"settings": SETTINGS})
            with self.assertRaisesRegex(ValueError, "invalid deployment"):
                await ambient.Processor(self.peer).initialize(
                    {"cpu_threads": 1, "extra": 1}
                )
            self.peer.binding = ""
            with self.assertRaisesRegex(ValueError, "invalid deployment"):
                await ambient.Processor(self.peer).initialize({"cpu_threads": 1})

    async def test_description_and_admission(self) -> None:
        describe = REQUEST | {"method": "describe", "arguments": {}}
        description = await self.module.invoke(1, describe)
        self.assertIn("settings", description)
        self.assertEqual(description, self.module.description)
        for invalid in (
            REQUEST | {"caller": {"module": "other", "instance": "r2"}},
            REQUEST | {"version": "1.0"},
            REQUEST | {"service": "eupho.app"},
            describe | {"arguments": START},
            REQUEST | {"arguments": {"input": INPUT, "handle": "test-task"}},
            REQUEST
            | {"arguments": START | {"settings": SETTINGS | {"threshold": True}}},
            REQUEST
            | {"arguments": START | {"settings": SETTINGS | {"cpu_threads": 1}}},
            REQUEST | {"arguments": START | {"cpu_threads": 1}},
            REQUEST | {"arguments": START | {"input": INPUT | {"path": "file"}}},
            REQUEST | {"arguments": START | {"handle": ""}},
        ):
            with self.assertRaises(ValueError):
                await self.module.invoke(2, invalid)
        self.peer.binding = ""
        with self.assertRaises(ValueError):
            await self.module.invoke(3, REQUEST)
        self.assertIsNone(self.module.job)

    async def test_single_open_ordered_emit_and_receipt(self) -> None:
        self.model.return_value = [{"data": {"score": 0.8}}, {"data": {"score": 0.7}}]
        custom = SETTINGS | {"category_filter": "exclude_speech"}
        self.assertEqual(
            await self.execute(START | {"settings": custom}),
            ["open", "emit", "emit", "complete"],
        )
        self.peer.create_pipe.assert_awaited_once_with("binding-1", "receive")
        self.assertEqual(
            self.peer.calls[0][1], {"handle": "test-task", "pipe_id": "opaque-pipe-id"}
        )
        self.peer.pipe.read.assert_awaited_with(1)
        self.peer.pipe.__exit__.assert_called_once()
        self.peer.cancel_pipe.assert_not_awaited()
        assert self.model.await_args is not None
        self.assertEqual(self.model.await_args.args[3], custom)
        self.assertEqual(
            [args["record"] for _, args in self.peer.calls[1:3]],
            self.model.return_value,
        )
        self.assertEqual(
            self.peer.calls[-1][1],
            {"handle": "test-task", "size": 10, "sha256": self.digest},
        )

    async def test_empty_result_and_unknown_terminal_never_replayed(self) -> None:
        self.peer.bad_ack = "complete"
        self.assertEqual(await self.execute(), ["open", "complete"])

    async def test_next_start_arrives_with_previous_receipt(self) -> None:
        terminal = asyncio.Event()
        original = self.peer.call

        async def call(binding: str, method: str, args: main.Frame) -> main.Frame:
            result = await original(binding, method, args)
            if method == "complete":
                self.peer.pipe.read.side_effect = [b"0123456789", b""]
                terminal.set()  # 应答已发出，旧的绑定监听任务尚未退出。
            return result

        with patch.object(self.peer, "call", call):
            await self.module.invoke(1, REQUEST)
            await asyncio.wait_for(terminal.wait(), 2)
            self.assertEqual(await self.module.invoke(2, REQUEST), {"accepted": True})
            assert self.module.job
            await asyncio.wait_for(self.module.job, 2)
        self.assertEqual([m for m, _ in self.peer.calls], ["open", "complete"] * 2)

    async def test_no_partial_completion_on_bad_emit_ack(self) -> None:
        self.model.return_value = [{}, {}]
        self.peer.bad_ack = "emit"
        self.assertEqual(await self.execute(), ["open", "emit", "fail"])

    async def test_reject_before_open(self) -> None:
        for change in (
            {"file_size_bytes": MAX_INPUT + 1},
            {"ended_at": None},
            {"file_size_bytes": 0},
            {"media_type": "text/plain"},
        ):
            self.peer.calls.clear()
            self.assertEqual(
                await self.execute(START | {"input": INPUT | change}), ["reject"]
            )
        self.peer.create_pipe.assert_not_awaited()

    async def test_invalid_open_receipt_withdraws_without_read_or_retry(self) -> None:
        self.peer.cancel_pipe.side_effect = RuntimeError("possibly accepted")
        for reply in (
            {},
            {"size": 10, "extra": 0},
            {"size": 11},
            {"size": 10.0},
            {"size": True},
        ):
            with self.subTest(reply=reply):
                self.peer.calls.clear()
                self.peer.create_pipe.reset_mock()
                self.peer.cancel_pipe.reset_mock()
                self.peer.pipe.reset_mock()
                self.peer.open_reply = reply
                self.assertEqual(await self.execute(), ["open", "fail"])
                self.peer.create_pipe.assert_awaited_once()
                self.peer.pipe.read.assert_not_awaited()
                self.peer.pipe.__exit__.assert_called_once()
                self.peer.cancel_pipe.assert_awaited_once_with("opaque-pipe-id")
                self.decode.assert_not_awaited()

    async def test_create_failure_does_not_fall_back(self) -> None:
        self.peer.create_pipe.side_effect = TimeoutError("private")
        self.assertEqual(await self.execute(), ["fail"])
        self.peer.create_pipe.assert_awaited_once()
        self.peer.cancel_pipe.assert_not_awaited()
        self.decode.assert_not_awaited()

    async def test_unknown_open_withdraws_once(self) -> None:
        original = self.peer.call

        async def call(binding: str, method: str, args: main.Frame) -> main.Frame:
            result = await original(binding, method, args)
            if method == "open":
                raise TimeoutError("private")
            return result

        with patch.object(self.peer, "call", call):
            self.assertEqual(await self.execute(), ["open", "fail"])
        self.peer.create_pipe.assert_awaited_once()
        self.peer.pipe.read.assert_not_awaited()
        self.peer.pipe.__exit__.assert_called_once()
        self.peer.cancel_pipe.assert_awaited_once_with("opaque-pipe-id")

    async def test_truncated_source_closes_without_reopen(self) -> None:
        self.peer.pipe.read.side_effect = [b"short", b""]
        self.assertEqual(await self.execute(), ["open", "fail"])
        self.peer.create_pipe.assert_awaited_once()
        self.peer.cancel_pipe.assert_not_awaited()
        self.peer.pipe.__exit__.assert_called_once()
        self.decode.assert_not_awaited()

    async def test_lost_binding_before_open_ack_withdraws(self) -> None:
        entered = asyncio.Event()

        async def pending(binding: str, method: str, args: main.Frame) -> None:
            entered.set()
            await asyncio.Event().wait()

        with patch.object(self.peer, "call", AsyncMock(side_effect=pending)) as call:
            await self.module.invoke(1, REQUEST)
            await asyncio.wait_for(entered.wait(), 2)
            self.peer.pipe.read.assert_not_awaited()
            self.peer.binding = "binding-2"
            self.peer.changed.set()
            assert self.module.job
            await asyncio.wait_for(self.module.job, 2)
            call.assert_awaited_once()
        self.peer.pipe.__exit__.assert_called_once()
        self.peer.cancel_pipe.assert_awaited_once_with("opaque-pipe-id")
        self.decode.assert_not_awaited()

    async def test_shutdown_during_read_closes_accepted_pipe(self) -> None:
        entered = asyncio.Event()

        async def pending(_: int) -> None:
            entered.set()
            await asyncio.Event().wait()

        self.peer.pipe.read.side_effect = pending
        await self.module.invoke(1, REQUEST)
        await asyncio.wait_for(entered.wait(), 2)
        await asyncio.wait_for(self.module.close(), 2)
        self.peer.pipe.__exit__.assert_called_once()
        self.peer.cancel_pipe.assert_not_awaited()
        self.assertEqual([m for m, _ in self.peer.calls], ["open"])
        self.decode.assert_not_awaited()

    async def test_failure_classification_and_redaction(self) -> None:
        for stage, error, outcome in (
            (self.decode, InvalidAudio("private"), "reject"),
            (self.model, RuntimeError("private"), "fail"),
        ):
            self.peer.calls.clear()
            self.peer.pipe.read.side_effect = [b"0123456789", b""]
            stage.side_effect = error
            self.assertEqual(await self.execute(), ["open", outcome])
            self.assertNotIn("private", repr(self.peer.calls))
            stage.side_effect = None

    async def test_busy_and_lost_binding_or_shutdown(self) -> None:
        entered, cancelled = asyncio.Event(), asyncio.Event()

        async def wait(*_: Any, cpu_threads: int) -> None:
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

        self.model.side_effect = wait
        for stopping in (False, True):
            self.peer.calls.clear()
            entered.clear()
            cancelled.clear()
            self.peer.binding = "binding-1"
            self.peer.pipe.read.side_effect = [b"0123456789", b""]
            await self.module.invoke(1, REQUEST)
            await asyncio.wait_for(entered.wait(), 2)
            with self.assertRaises(RuntimeError):
                await self.module.invoke(2, REQUEST)
            if stopping:
                await self.module.close()
            else:
                self.peer.binding = "binding-2"
                self.peer.changed.set()
                assert self.module.job
                await asyncio.wait_for(self.module.job, 2)
            self.assertTrue(cancelled.is_set())
            self.assertEqual([m for m, _ in self.peer.calls], ["open"])

    def test_manifest(self) -> None:
        doc = tomllib.loads((main.ROOT / "package.toml").read_text())
        package = doc["package"]
        self.assertEqual((package["namespace"], package["id"]), ("eupho", "audio"))
        self.assertEqual(package["version"], "0.5.0")
        versions = {"ambient": ("0.4.0", "4.0"), "asr": ("0.2.0", "4.1")}
        self.assertCountEqual([m["id"] for m in doc["modules"]], versions.keys())
        for module in doc["modules"]:
            name = module["id"]
            version, required = versions[name]
            context = {
                "service": "eupho.task_context",
                "version": required,
                "optional": False,
            }
            self.assertEqual(module["version"], version)
            self.assertIs(module["pipe"], True)
            self.assertEqual(module["provides"], {"eupho.processor": ["2.0"]})
            self.assertEqual(module["requires"], [context])
            self.assertEqual(module["command"], ["./launch", name])
        self.assertTrue(os.access(main.ROOT / "launch", os.X_OK))

    async def test_cancel_reaps_inference_process(self) -> None:
        stub = self.scratch / "stub.py"
        stub.write_text(
            "import os,time\nopen(str(os.getpid())+'.pid','w').close()\ntime.sleep(30)\n"
        )
        with (
            TemporaryFile(dir=self.scratch) as pcm,
            patch.object(worker, "__file__", str(stub)),
            patch.dict(os.environ, TENON_MODULE_CACHE=str(self.scratch)),
        ):
            task = asyncio.create_task(
                worker.infer(
                    pcm,
                    RATE,
                    datetime.fromisoformat(INPUT["started_at"]),
                    SETTINGS,
                    self.scratch,
                    cpu_threads=1,
                )
            )
            try:
                async with asyncio.timeout(3):
                    while not (markers := list(self.scratch.glob("*.pid"))):
                        await asyncio.sleep(0.02)
                pid = int(markers[0].stem)
            finally:
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
            with self.assertRaises(ProcessLookupError):
                os.kill(pid, 0)
