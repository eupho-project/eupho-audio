"""环境音入口：每份录音使用独立设置快照和推理进程。"""

import asyncio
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

    def inference(self, options: protocol.Frame) -> protocol.Inference:
        if set(options) != {"settings"}:
            raise ValueError("invalid ambient settings")
        settings = protocol.as_object(options["settings"]).copy()
        Settings.parse(settings)

        async def run(
            pcm: IO[bytes], frames: int, start: datetime, scratch: Path, span: timedelta
        ) -> InferenceResult:
            return InferenceResult(await infer(pcm, frames, start, settings, scratch))

        return run


async def main() -> None:
    await protocol.serve(Processor)


if __name__ == "__main__":
    asyncio.run(main())
