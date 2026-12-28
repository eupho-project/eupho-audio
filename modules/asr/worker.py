"""Single resident NPU child. The only request payload is bounded mono PCM16."""

import asyncio
import ctypes
import os
import secrets
import signal
import socket
import struct
import sys
from contextlib import suppress
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import IO, BinaryIO, cast

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from modules.asr import moss, processor
from modules.asr.quality import Reason, WindowError
from modules.common.result import InferenceResult

_HEADER = struct.Struct("!16sI")
_READY = b"MOSS/1\n"
_LIMIT = 256 * 1024


def environment(cache: Path, scratch: Path) -> dict[str, str]:
    cann = str(moss.CANN)
    return {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": str(scratch),
        "TMPDIR": str(scratch),
        "USER": "asr",
        "TENON_MODULE_CACHE": str(cache),
        "ASCEND_HOME_PATH": cann,
        "ASCEND_TOOLKIT_HOME": cann,
        "ASCEND_AICPU_PATH": cann,
        "ASCEND_OPP_PATH": f"{cann}/opp",
        "ASCEND_PROCESS_LOG_PATH": str(scratch / "log"),
        "LD_LIBRARY_PATH": ":".join(
            [
                f"{cann}/lib64",
                f"{cann}/lib64/plugin/opskernel",
                f"{cann}/lib64/plugin/nnengine",
                "/usr/local/Ascend/driver/lib64/common",
                "/usr/local/Ascend/driver/lib64/driver",
                "/usr/local/dcmi",
            ]
        ),
        "HF_HUB_OFFLINE": "1",
        "HF_HOME": str(scratch / "hf"),
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "OMP_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "1",
        "TORCHINDUCTOR_CACHE_DIR": str(scratch / "torch"),
    }


def _step(stream: BinaryIO, model: moss.Moss) -> bool:
    header = stream.read(_HEADER.size)
    if not header:
        return False
    key, size = _HEADER.unpack(header)
    if not 0 < size <= 2 * processor.WINDOW or size % 2:
        raise ValueError("invalid PCM request")
    pcm = stream.read(size)
    if len(pcm) != size:
        raise EOFError
    try:
        data = b"T" + model.transcribe(pcm).encode()
    except WindowError as exc:
        data = b"F" + exc.reason.value.encode("ascii")
    if len(data) > _LIMIT:
        raise ValueError("oversized generation")
    stream.write(_HEADER.pack(key, len(data)) + data)
    stream.flush()
    return True


def run(fd: int, parent: int) -> None:
    # Exit also on a crashed controller, even when inside a long model call.
    if ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) or os.getppid() != parent:
        raise RuntimeError("lost controller")
    with socket.socket(fileno=fd) as channel, channel.makefile("rwb") as stream:
        model = moss.Moss()
        channel.sendall(_READY)
        while _step(cast(BinaryIO, stream), model):
            pass


class Worker:
    def __init__(self) -> None:
        self.child: asyncio.subprocess.Process | None = None
        self.channel: socket.socket | None = None
        self.work: TemporaryDirectory[str] | None = None
        self.busy = False
        self._closing: asyncio.Task[None] | None = None

    async def _read(self, n: int) -> bytes:
        channel = self.channel
        if channel is None:
            raise RuntimeError("worker stopped")
        data = bytearray()
        while len(data) < n:
            part = await asyncio.get_running_loop().sock_recv(channel, n - len(data))
            if not part:
                raise EOFError("inference worker closed")
            data.extend(part)
        return bytes(data)

    async def start(self) -> None:
        if self._closing is not None:
            await self.close()
        if self.child is not None:
            if self.child.returncode is None and self.channel is not None:
                return
            await self.close()
        cache = Path(os.environ["TENON_MODULE_CACHE"])
        self.work = TemporaryDirectory(dir=cache, prefix=".worker-")
        scratch = Path(self.work.name)
        try:
            self.channel, peer = socket.socketpair()
            self.channel.setblocking(False)
            with peer:
                self.child = await asyncio.create_subprocess_exec(
                    cache / "npu-venv/bin/python",
                    "-IB",
                    Path(__file__).resolve(),
                    str(peer.fileno()),
                    str(os.getpid()),
                    pass_fds=(peer.fileno(),),
                    cwd=scratch,
                    env=environment(cache, scratch),
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                )
            async with asyncio.timeout(180):
                if await self._read(len(_READY)) != _READY:
                    raise ValueError("invalid worker greeting")
        except BaseException:
            await self.close()
            raise

    async def _request(self, pcm: bytes) -> str:
        if (
            self.channel is None
            or not 0 < len(pcm) <= 2 * processor.WINDOW
            or len(pcm) % 2
        ):
            raise ValueError("invalid worker request")
        nonce = secrets.token_bytes(16)
        async with asyncio.timeout(120):
            await asyncio.get_running_loop().sock_sendall(
                self.channel, _HEADER.pack(nonce, len(pcm)) + pcm
            )
            key, size = _HEADER.unpack(await self._read(_HEADER.size))
            if key != nonce or not 0 < size <= _LIMIT:
                raise ValueError("invalid worker response")
            reply = await self._read(size)
        if reply[:1] == b"F":
            raise WindowError(Reason(reply[1:].decode("ascii")))
        if reply[:1] != b"T":
            raise ValueError("invalid worker message")
        return reply[1:].decode()

    async def recognize_window(self, pcm: bytes) -> str:
        # After a crash or timeout only a new window may start a fresh peer.
        # A failed startup or invalid frame is a task-level failure, not silence.
        await self.start()
        try:
            return await self._request(pcm)
        except (TimeoutError, ConnectionError, EOFError) as exc:
            await self.close()
            reason = (
                Reason.TIMEOUT if isinstance(exc, TimeoutError) else Reason.INFERENCE
            )
            raise WindowError(reason) from None

    async def infer(
        self,
        pcm: IO[bytes],
        frames: int,
        start: datetime,
        scratch: Path,
        span: timedelta,
    ) -> InferenceResult:
        if self.busy:
            raise RuntimeError("busy")
        self.busy = True
        try:
            result = await processor.process(pcm, frames, start, self.recognize_window)
        except BaseException:
            # Never reuse an indeterminate response or a cancelled generation.
            await self.close()
            raise
        finally:
            self.busy = False
        return result.for_core(span)

    async def close(self) -> None:
        # A second cancellation (e.g. a binding change during failure cleanup)
        # must not interrupt reaping or let the next request reuse a half-closed peer.
        if self._closing is None:
            self._closing = asyncio.create_task(self._reap())
        closing = self._closing
        cancelled = False
        while not closing.done():
            try:
                await asyncio.shield(closing)
            except asyncio.CancelledError:
                cancelled = True
        if self._closing is closing:
            self._closing = None
        closing.result()
        if cancelled:
            raise asyncio.CancelledError

    async def _reap(self) -> None:
        if self.channel is not None:
            self.channel.close()
            self.channel = None
        child = self.child
        if child is not None:
            try:
                await asyncio.wait_for(child.wait(), timeout=1)
            except TimeoutError:
                with suppress(ProcessLookupError):
                    child.kill()
                await child.wait()
            self.child = None
        if self.work is not None:
            self.work.cleanup()
            self.work = None


if __name__ == "__main__":
    run(int(sys.argv[1]), int(sys.argv[2]))
