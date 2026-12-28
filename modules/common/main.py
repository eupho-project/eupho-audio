"""eupho.processor 2.0 入口。Tenon 管理连接；每次只处理一份已获授权的录音。"""

import asyncio
import json
import os
import tomllib
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryFile
from typing import IO, Any, ClassVar, cast

from .decoder import InvalidAudio, decode
from .pcm import MAX_INPUT
from .result import InferenceResult
from .source import receive_source

type Frame = dict[str, Any]
type Inference = Callable[
    [IO[bytes], int, datetime, Path, timedelta], Awaitable[InferenceResult]
]
ROOT = Path(__file__).resolve().parents[2]
CORE = "eupho.core.main"
INPUT = {
    "type",
    "format",
    "media_type",
    "started_at",
    "ended_at",
    "timezone",
    "file_size_bytes",
}


class Interrupted(Exception):
    """绑定失效，旧任务不可转交。"""


def as_object(value: object) -> Frame:
    if not isinstance(value, dict):
        raise TypeError("expected an object")
    return cast(Frame, value)


def _time(value: object) -> datetime:
    if not isinstance(value, str):
        raise InvalidAudio
    try:
        instant = datetime.fromisoformat(value)
        if instant.utcoffset() is None:
            raise InvalidAudio
        return instant.astimezone(UTC)
    except ValueError, OverflowError:
        raise InvalidAudio from None


class Processor(ABC):
    module: ClassVar[Path]
    context_version: ClassVar[str]

    def __init__(self, link: Any):
        self.link = link
        self.description: Frame = json.loads(
            (self.module / "description.json").read_bytes()
        )
        self.job: asyncio.Task[None] | None = None
        self.finishing = False
        self.closed = False

    async def initialize(self, config: Frame) -> None:
        cache = Path(os.environ["TENON_MODULE_CACHE"])
        if (
            config
            or not self.binding()
            or not Path(self.link.resources["runtime"]).is_dir()
            or cache.resolve(strict=True) != cache
            or Path(self.link.resources["cache"]) != cache
        ):
            raise ValueError("invalid deployment")

    @abstractmethod
    def inference(self, options: Frame) -> Inference:
        """接手前校验模块专属参数，返回仅供本次任务使用的推理入口。"""

    def binding(self) -> str | None:
        return self.link.select("eupho.task_context", CORE, self.context_version)

    async def invoke(self, _: int, params: Frame) -> Frame:
        args = as_object(params.get("arguments"))
        caller = as_object(params.get("caller"))
        binding = self.binding()
        if (
            not binding
            or params.get("service") != "eupho.processor"
            or params.get("version") != "2.0"
            or caller.get("module") != CORE
            or not isinstance(caller.get("instance"), str)
            or not caller["instance"].strip()
        ):
            raise ValueError("invalid caller or binding")
        if params.get("method") == "describe" and not args:
            return self.description
        if (
            params.get("method") != "start"
            or not {"handle", "input"} <= args.keys()
            or not isinstance(args["handle"], str)
            or not args["handle"].strip()
            or set(as_object(args["input"])) != INPUT
            or type(args["input"]["file_size_bytes"]) is not int
            or args["input"]["file_size_bytes"] < 0
        ):
            raise ValueError("invalid start")
        if self.closed:
            raise RuntimeError("closed")
        infer = self.inference({k: args[k] for k in args.keys() - {"handle", "input"}})
        previous = self.job
        if previous and not previous.done():
            if not self.finishing:
                raise RuntimeError("busy")
            # Core 的终态应答和下一条 start 可以在同一次读管道中到达。
            # 等上次任务回收监听器，不取消它，也不接受并发抢占或换绑。
            await asyncio.shield(previous)
            if self.closed or self.job is not previous or binding != self.binding():
                raise RuntimeError("busy")
        self.finishing = False
        # SDK 在 handler 返回时写出接手应答；后台任务不继承父调用编号。
        self.job = asyncio.create_task(self._run(binding, args, infer))
        return {"accepted": True}

    async def close(self) -> None:
        self.closed = True
        if self.job and not self.job.done():
            self.job.cancel()
            await asyncio.gather(self.job, return_exceptions=True)

    async def _run(self, binding: str, args: Frame, infer: Inference) -> None:
        async def watch() -> None:
            while True:
                self.link.changed.clear()
                if binding != self.binding():
                    return
                await self.link.changed.wait()

        work = asyncio.create_task(self._attempt(binding, args, infer))
        lost = asyncio.create_task(watch())
        try:
            await asyncio.wait((work, lost), return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in (work, lost):
                if not task.done():
                    task.cancel()
            await asyncio.gather(work, lost, return_exceptions=True)

    async def _attempt(self, binding: str, args: Frame, infer: Inference) -> None:
        auth = {"handle": args["handle"]}

        async def call(method: str, payload: Frame) -> Frame:
            if binding != self.binding():
                raise Interrupted
            if method in ("complete", "reject", "fail"):
                self.finishing = True
            result = await self.link.call(binding, method, auth | payload)
            if binding != self.binding():
                raise Interrupted
            result = as_object(result)
            if method != "open" and (
                set(result) != {"received"} or result["received"] is not True
            ):
                raise ValueError("invalid receipt")
            return result

        async def receive(size: int, raw: IO[bytes]) -> str:
            if binding != self.binding():
                raise Interrupted
            pipe = await self.link.create_pipe(binding, "receive")
            accepted = False
            try:
                with pipe:
                    reply = await call("open", {"pipe_id": pipe.pipe_id})
                    if (
                        set(reply) != {"size"}
                        or type(reply["size"]) is not int
                        or reply["size"] != size
                    ):
                        raise ValueError("invalid open receipt")
                    accepted = True
                    return await receive_source(pipe, size, raw)
            finally:
                if not accepted:
                    # 回执丢失时对端可能已接受；撤回失败不能覆盖原始异常或取消。
                    with suppress(Exception):
                        async with asyncio.timeout(1):
                            await self.link.cancel_pipe(pipe.pipe_id)

        async def run() -> Frame:
            source = args["input"]
            size = source["file_size_bytes"]
            if (
                not size
                or source["type"] != "audio"
                or source["format"] is not None
                or source["media_type"] not in ("audio/wav", "audio/mp4")
            ):
                raise InvalidAudio
            start = _time(source["started_at"])
            end = _time(source["ended_at"])
            if end <= start:
                raise InvalidAudio
            scratch = Path(self.link.resources["runtime"])
            with TemporaryFile(dir=scratch) as raw, TemporaryFile(dir=scratch) as pcm:
                digest = await receive(size, raw)
                span = end - start
                frames = await decode(raw, source["media_type"], size, pcm, span)
                if binding != self.binding():
                    raise Interrupted
                result = await infer(pcm, frames, start, scratch, span)
            receipt: Frame = {"size": size, "sha256": digest}
            if result.coverage is not None:
                if self.context_version != "4.1":
                    raise ValueError("unsupported partial result")
                receipt["coverage"] = result.coverage
            for record in result.records:
                await call("emit", {"record": record})
            return receipt

        # 终态只发一次，放在异常处理之外，回执丢失时不能再补发另一种终态。
        if args["input"]["file_size_bytes"] > MAX_INPUT:
            await call(
                "reject",
                {"reason": "input-too-large", "message": "录音超过 128 MiB 上限。"},
            )
            return
        try:
            async with asyncio.timeout(1800):
                receipt = await run()
        except Interrupted:
            return
        except InvalidAudio:
            await call(
                "reject",
                {
                    "reason": "invalid-input",
                    "message": "录音格式、内容或时长不符合要求。",
                },
            )
        except Exception:  # noqa: BLE001 -- 包括 SDK 调用异常，不把内部错误转交给 Core。
            await call("fail", {"reason": "processor-failed"})
        else:
            await call("complete", receipt)


async def serve(factory: type[Processor]) -> None:
    sdk = import_module("tenon_sdk")
    link = await sdk.Session.stdio(busy_type="overloaded")
    processor = factory(link)
    manifest = tomllib.loads((ROOT / "package.toml").read_text(encoding="utf-8"))
    package = manifest["package"]
    (module,) = (m for m in manifest["modules"] if m["id"] == processor.module.name)
    identity = f"{package['namespace']}.{package['id']}.{module['id']}"

    async def invoke(key: int, params: Frame) -> Frame:
        try:
            return await processor.invoke(key, params)
        except TypeError, ValueError:
            raise sdk.ServiceError("invalid-request") from None
        except RuntimeError:
            raise sdk.ServiceError("overloaded") from None

    await link.run(
        identity, module["version"], processor.initialize, invoke, close=processor.close
    )
