"""在原件的采样时钟上切窗、解析模型时间标记并生成语音记录。"""

import json
import re
from collections.abc import Awaitable, Callable, Iterator
from datetime import UTC, datetime
from typing import IO, Any

from modules.common.pcm import MAX_SECONDS, RATE, duration, instant

MODEL = "moss-transcribe-diarize-e8681d68-bf16-asr-v1"
WINDOW = RATE * 30
HOP = RATE // 100
MAX_RECORDS = 4096
MAX_BYTES = 8 << 20
_TIME = r"\[([0-9]{1,5}(?:\.[0-9]{1,6})?)\]"
_HEADER = _TIME + r"\[S[0-9]{1,4}\]"
_TURN = re.compile(
    _HEADER + r"(.*?)" + _TIME + r"\s*(?=\Z|" + _HEADER + r")", re.DOTALL
)
_END = re.compile(r"""(?:[。！？!?]+|(?<!\d)\.(?=\s|$)|\n+)[”’」』"']*""")


class Incomplete(Exception):
    """A generation or timestamp boundary is incomplete, never a successful prefix."""


def _levels(pcm: bytes) -> list[int]:
    # 10 ms 峰值；只选低能量切点，不用响度门限删除短语音。
    signal = memoryview(pcm).cast("h")
    return [max(map(abs, signal[i : i + HOP])) for i in range(0, len(signal), HOP)]


def windows(pcm: IO[bytes], frames: int) -> Iterator[tuple[int, bytes]]:
    if type(frames) is not int or not RATE <= frames <= MAX_SECONDS * RATE:
        raise ValueError("invalid PCM length")
    offset = 0
    while offset < frames:
        pcm.seek(2 * offset)
        length = min(WINDOW, frames - offset)
        block = pcm.read(2 * length)
        if len(block) != 2 * length:
            raise ValueError("short PCM")
        if frames - offset > WINDOW:
            # 选最后六秒内最安静的 120 ms，避免剩下不足一秒的尾窗。
            lo = WINDOW - 6 * RATE
            hi = min(WINDOW, frames - offset - RATE)
            levels = _levels(block[2 * lo : 2 * hi])
            cut = min(
                range(6, len(levels) - 5),
                key=lambda i: (sum(levels[i - 6 : i + 6]), -i),
            )
            length = lo + cut * HOP
        yield offset, block[: 2 * length]
        offset += length
    if pcm.read(1):
        raise ValueError("excess PCM")


def _sentences(
    first: int, last: int, words: str, pcm: bytes
) -> Iterator[tuple[int, int, str]]:
    # 只有模型将多个句子合并、且语音里确有足够独立停顿时，才细分时间。
    ends = [m.end() for m in _END.finditer(words) if words[m.end() :].strip()]
    if ends and len(ends) <= 32:
        levels = _levels(pcm[first * 2 : last * 2])
        floor = max(levels) // 30
        pauses: list[tuple[int, int]] = []
        start = 0
        for i, peak in enumerate(levels):
            if peak > floor:
                if start > 0 and i - start >= 10:
                    pauses.append((i - start, first + ((i + start) // 2) * HOP))
                start = i + 1
        if len(pauses) >= len(ends):
            cuts = sorted(t for _, t in sorted(pauses, reverse=True)[: len(ends)])
            cursor = 0
            for end, cut in zip(ends, cuts, strict=True):
                sentence = words[cursor:end].strip()
                if sentence:
                    yield first, cut, sentence
                    first = cut
                cursor = end
            words = words[cursor:].strip()
    yield first, last, words


def parse(raw: str, pcm: bytes) -> list[tuple[int, int, str]]:
    text = raw.strip()
    frames = len(pcm) // 2
    rows: list[tuple[int, int, str]] = []
    pos = 0
    while pos < len(text):
        match = _TURN.match(text, pos)
        if not match or len(rows) >= 1024:
            raise Incomplete
        start, words, end = match.group(1, 2, 3)
        words = words.strip()
        first, last = round(float(start) * RATE), round(float(end) * RATE)
        # MOSS uses decimal seconds. Allow at most one 10 ms tick of rounding at EOF.
        if not 0 <= first < min(last, frames) or last > frames + HOP:
            raise Incomplete
        if (
            len(words) > 16384
            or "\0" in words
            or re.search(r"\[S\d+\]", words)
            or re.search(_TIME + r"\s*" + _TIME, words)
        ):
            raise Incomplete
        # MOSS can emit a complete timestamp pair with no lexical content.
        # Validate both bounds but never invent a record for such a span.
        if words:
            rows.extend(_sentences(first, min(last, frames), words, pcm))
        pos = match.end()
    return sorted(rows, key=lambda row: row[0])


type Recognize = Callable[[bytes], Awaitable[str]]


async def _transcribe(
    block: bytes, recognize: Recognize, depth: int = 0
) -> list[tuple[int, int, str]]:
    if not block.strip(b"\0"):
        return []
    try:
        return parse(await recognize(block), block)
    except Incomplete:
        # 仅从已有 PCM 缩窗重新计算；绝不重开原件或忽略失败区间。
        if depth >= 3 or len(block) < 4 * RATE:
            raise
        middle = len(block) // 4
        left = await _transcribe(block[: 2 * middle], recognize, depth + 1)
        right = await _transcribe(block[2 * middle :], recognize, depth + 1)
        return left + [(a + middle, b + middle, s) for a, b, s in right]


async def process(
    pcm: IO[bytes], frames: int, start: datetime, recognize: Recognize
) -> list[dict[str, Any]]:
    if start.utcoffset() is None:
        raise ValueError("missing capture timezone")
    origin = start.astimezone(UTC)
    records: list[dict[str, Any]] = []
    size = 0
    for offset, block in windows(pcm, frames):
        for first, last, text in await _transcribe(block, recognize):
            record: dict[str, Any] = {
                "type": "speech",
                "format": "eupho_audio.speech.v1",
                "evidence": "inferred",
                "started_at": instant(origin + duration(offset + first)),
                "ended_at": instant(origin + duration(offset + last)),
                "data": {"text": text, "speaker": {}, "model_version": MODEL},
            }
            size += len(
                json.dumps(record, ensure_ascii=False, separators=(",", ":")).encode()
            )
            if len(records) >= MAX_RECORDS or size > MAX_BYTES:
                raise ValueError("too many speech results")
            records.append(record)
    return records
