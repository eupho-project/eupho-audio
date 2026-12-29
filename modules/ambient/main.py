"""环境音入口：每份录音使用独立设置快照和推理进程。"""

import asyncio
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import IO

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from modules.ambient.processor import Settings
from modules.ambient.worker import infer
from modules.common import main as protocol
from modules.common.result import InferenceResult


class Processor(protocol.Processor):
    module = Path(__file__).resolve().parent
    context_version = "4.0"
    cpu_threads: int | None = None

    async def initialize(self, config: protocol.Frame) -> None:
        if self.closed or self.cpu_threads is not None:
            raise RuntimeError("invalid lifecycle")
        available = len(os.sched_getaffinity(0))
        remaining = config.copy()
        if remaining.pop("device", "cpu") != "cpu":
            raise ValueError("ambient device must be cpu")
        threads = remaining.pop("cpu_threads", min(16, available))
        if type(threads) is not int or not 1 <= threads <= available:
            raise ValueError("invalid ambient cpu_threads")
        # 公共入口仍负责拒绝所有未知字段并检查绑定、缓存及运行目录。
        await super().initialize(remaining)
        self.cpu_threads = threads

    def inference(self, options: protocol.Frame) -> protocol.Inference:
        threads = self.cpu_threads
        if threads is None:
            raise RuntimeError("not initialized")
        if set(options) != {"settings"}:
            raise ValueError("invalid ambient settings")
        settings = protocol.as_object(options["settings"]).copy()
        Settings.parse(settings)

        async def run(
            pcm: IO[bytes], frames: int, start: datetime, scratch: Path, span: timedelta
        ) -> InferenceResult:
            return InferenceResult(
                await infer(pcm, frames, start, settings, scratch, cpu_threads=threads)
            )

        return run


async def main() -> None:
    await protocol.serve(Processor)


if __name__ == "__main__":
    asyncio.run(main())
