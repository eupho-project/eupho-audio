"""从已获 Core 回执的 Tenon Pipe 顺序读取本次任务的原件。"""

import asyncio
import hashlib
from typing import IO, Protocol

from .pcm import MAX_INPUT

STALLED = 45.0
READ_TIMEOUT = 5.0


class Reader(Protocol):
    async def read(self, size: int, /) -> bytes: ...


async def receive_source(pipe: Reader, expected: int, source: IO[bytes]) -> str:
    """按实际收到的字节计算回执；读满声明长度后还必须等到 EOF。"""
    if type(expected) is not int or not 0 < expected <= MAX_INPUT:
        raise ValueError("invalid source size")
    digest = hashlib.sha256()
    remaining = expected
    async with asyncio.timeout(STALLED) as deadline:
        while remaining:
            async with asyncio.timeout(READ_TIMEOUT):
                data = await pipe.read(min(remaining, 64 * 1024))
            if not data:
                raise EOFError("truncated input")
            if len(data) > remaining:
                raise ValueError("excess input")
            if source.write(data) != len(data):
                raise OSError("partial write")
            digest.update(data)
            remaining -= len(data)
            deadline.reschedule(asyncio.get_running_loop().time() + STALLED)
        async with asyncio.timeout(READ_TIMEOUT):
            if await pipe.read(1):
                raise ValueError("excess input")
    return digest.hexdigest()
