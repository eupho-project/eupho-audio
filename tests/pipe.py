"""用锁定的 Tenon Python SDK 和真实匿名管道验证背压；不启动宿主。"""

import asyncio
import hashlib
import io
import os
from importlib import import_module

from modules.ambient.source import receive_source


async def verify() -> None:
    sdk = import_module("tenon_sdk")
    data = bytes(range(256)) * 8192
    out = io.BytesIO()
    read_fd, write_fd = os.pipe2(os.O_NONBLOCK | os.O_CLOEXEC)
    with (
        sdk.Pipe("test", read_fd, False) as reader,
        sdk.Pipe("test", write_fd, True) as writer,
    ):

        async def send() -> None:
            try:
                await writer.write(data)
            finally:
                writer.close()

        async with asyncio.timeout(10), asyncio.TaskGroup() as group:
            group.create_task(send())
            digest = await receive_source(reader, len(data), out)
    if out.getvalue() != data or digest != hashlib.sha256(data).hexdigest():
        raise AssertionError("incorrect pipe transfer")
    print("Tenon SDK Pipe：2 MiB 合成数据、EOF 和 SHA-256 核验通过。")


if __name__ == "__main__":
    asyncio.run(verify())
