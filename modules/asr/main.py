"""语音转写入口：每个模块实例持有一个可恢复的推理 Worker。"""

import asyncio
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from modules.asr.processor import MAX_BATCH
from modules.asr.worker import Worker
from modules.common import main as protocol


class Processor(protocol.Processor):
    module = Path(__file__).resolve().parent
    context_version = "4.1"
    worker: Worker | None = None

    async def initialize(self, config: protocol.Frame) -> None:
        remaining = config.copy()
        if remaining.pop("device", "npu") != "npu":
            raise ValueError("ASR device must be npu")
        batch_size = remaining.pop("batch_size", MAX_BATCH)
        if type(batch_size) is not int or not 1 <= batch_size <= MAX_BATCH:
            raise ValueError("invalid ASR batch_size")
        await super().initialize(remaining)
        if self.worker is not None or self.closed:
            raise RuntimeError("invalid lifecycle")
        worker = Worker(batch_size=batch_size)
        try:
            await worker.start()
            if self.closed:
                raise RuntimeError("closed during startup")
        except BaseException:
            await worker.close()
            raise
        self.worker = worker

    def inference(self, options: protocol.Frame) -> protocol.Inference:
        if options:
            raise ValueError("unexpected ASR arguments")
        if self.worker is None:
            raise RuntimeError("not initialized")
        return self.worker.infer

    async def close(self) -> None:
        await super().close()
        if self.worker is not None:
            worker, self.worker = self.worker, None
            await worker.close()


async def main() -> None:
    await protocol.serve(Processor)


if __name__ == "__main__":
    asyncio.run(main())
