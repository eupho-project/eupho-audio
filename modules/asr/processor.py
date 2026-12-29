"""在原件的采样时钟上切窗、解析模型时间标记并生成语音记录。"""

import json
import re
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from itertools import batched
from typing import IO, Any

from modules.asr.quality import Reason, WindowError, check_text
from modules.common.pcm import MAX_SECONDS, RATE, duration, instant
from modules.common.result import Gap, InferenceResult

MODEL = "moss-transcribe-diarize-e8681d68-bf16-asr-v1"
WINDOW = RATE * 30
MAX_BATCH = 16
HOP = RATE // 100
MAX_RECORDS = 4096
MAX_BYTES = 8 << 20
MAX_UNITS = 2_147_483_647
MAX_GAPS = 128
_TIME = r"\[([0-9]{1,5}(?:\.[0-9]{1,6})?)\]"
_HEADER = _TIME + r"\[S[0-9]{1,4}\]"
_TURN = re.compile(
    _HEADER + r"(.*?)" + _TIME + r"\s*(?=\Z|" + _HEADER + r")", re.DOTALL
)
_END = re.compile(r"""(?:[。！？!?]+|(?<!\d)\.(?=\s|$)|\n+)[”’」』"']*""")


@dataclass(frozen=True)
class Window:
    """Half-open interval on the original PCM clock. No text or account data."""

    start_frame: int
    end_frame: int
    count: int
    failure: Reason | None = None

    @property
    def status(self) -> str:
        if self.failure is not None:
            return "failed"
        return "success" if self.count else "empty"


@dataclass
class Transcript:
    records: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])
    windows: list[Window] = field(default_factory=list[Window])

    def for_core(self, span: timedelta) -> InferenceResult:
        # Empty speech and silent PCM are successful units, independent of record count.
        succeeded = sum(w.failure is None for w in self.windows)
        failed = len(self.windows) - succeeded
        if not succeeded:
            raise RuntimeError("all ASR windows failed")
        if not failed:
            return InferenceResult(self.records)
        if max(succeeded, failed) > MAX_UNITS:
            raise ValueError("too many ASR windows")

        # Keep the sample clock, but never exceed the declared capture interval.
        # Interior cuts are on a 10 ms grid; round a fractional tail up only once.
        limit_ms = -(-span // timedelta(milliseconds=1))
        gaps: list[Gap] = []
        truncated = False
        for window in self.windows:
            if window.failure is None:
                continue
            start = window.start_frame * 1000 // RATE
            end = min(limit_ms, (window.end_frame * 1000 + RATE - 1) // RATE)
            if gaps:
                start = max(start, gaps[-1]["end_ms"])
            if not 0 <= start < end:
                continue  # No representable interval; still counted as a failed unit.
            if len(gaps) == MAX_GAPS:
                truncated = True
                break
            gaps.append(
                {"start_ms": start, "end_ms": end, "reason": window.failure.value}
            )
        return InferenceResult(
            self.records,
            {
                "succeeded_units": succeeded,
                "failed_units": failed,
                "gaps": gaps,
                "gaps_truncated": truncated,
            },
        )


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


def _turns(raw: str, frames: int, *, prefix: bool) -> list[tuple[int, int, str]]:
    text = raw.strip()
    rows: list[tuple[int, int, str]] = []
    pos = 0
    turns = 0
    empty_run = 0
    seen: dict[tuple[int, int], int] = {}
    parts: list[str] = []
    while pos < len(text):
        match = _TURN.match(text, pos)
        if prefix and (not match or match.end() == len(text)):
            # Until the next full header, even a trailing [1] could be speech.
            # Only the words before the first potential time marker are stable.
            header = re.compile(_HEADER).match(text, pos)
            if header:
                parts.append(text[header.end() :].partition("[")[0])
            break
        if not match or turns >= 1024:
            raise WindowError(Reason.OUTPUT)
        start, words, end = match.group(1, 2, 3)
        words = words.strip()
        first, last = round(float(start) * RATE), round(float(end) * RATE)
        # MOSS uses decimal seconds. Allow at most one 10 ms tick of rounding at EOF.
        if not 0 <= first < min(last, frames) or last > frames + HOP:
            raise WindowError(Reason.TIMESTAMP)
        if (
            len(words) > 16384
            or "\0" in words
            or re.search(r"\[S\d+\]", words)
            or re.search(_TIME + r"\s*" + _TIME, words)
        ):
            raise WindowError(Reason.OUTPUT)
        turns += 1
        last = min(last, frames)
        interval = (first, last)
        seen[interval] = seen.get(interval, 0) + 1
        empty_run = 0 if words else empty_run + 1
        if empty_run >= 12 or seen[interval] >= 4:
            raise WindowError(Reason.STRUCTURE_LOOP)
        if words:
            parts.append(words)
            rows.append((first, last, words))
        pos = match.end()
    check_text(parts)
    return rows


def check_prefix(raw: str, frames: int) -> None:
    """Do not classify incomplete output or timestamps during generation."""
    try:
        _turns(raw, frames, prefix=True)
    except WindowError as exc:
        if exc.reason in (Reason.STRUCTURE_LOOP, Reason.TEXT_LOOP):
            raise


def parse(raw: str, pcm: bytes) -> list[tuple[int, int, str]]:
    rows = [
        sentence
        for first, last, words in _turns(raw, len(pcm) // 2, prefix=False)
        for sentence in _sentences(first, last, words, pcm)
    ]
    return sorted(rows, key=lambda row: row[0])


type Recognize = Callable[[list[bytes]], Awaitable[list[str | Reason]]]


async def _recognized(
    pcm: IO[bytes], frames: int, recognize: Recognize, batch_size: int
) -> AsyncIterator[tuple[int, bytes, str | Reason]]:
    if type(batch_size) is not int or not 1 <= batch_size <= MAX_BATCH:
        raise ValueError("invalid ASR batch_size")
    # The batch never outlives this recording. Digital silence needs no inference
    # but still occupies its original position and counts as a successful unit.
    for group in batched(windows(pcm, frames), batch_size):
        active = {offset: block for offset, block in group if block.strip(b"\0")}
        replies = await recognize(list(active.values())) if active else []
        by_offset = dict(zip(active, replies, strict=True))
        for offset, block in group:
            yield offset, block, by_offset.get(offset, "")


async def process(
    pcm: IO[bytes],
    frames: int,
    start: datetime,
    recognize: Recognize,
    *,
    batch_size: int = MAX_BATCH,
) -> Transcript:
    if start.utcoffset() is None:
        raise ValueError("missing capture timezone")
    origin = start.astimezone(UTC)
    result = Transcript()
    size = 0
    async for offset, block, reply in _recognized(pcm, frames, recognize, batch_size):
        end = offset + len(block) // 2
        try:
            # Validate the entire window before staging even its first sentence.
            if isinstance(reply, Reason):
                raise WindowError(reply)
            rows = parse(reply, block)
        except WindowError as exc:
            result.windows.append(Window(offset, end, 0, exc.reason))
            continue
        result.windows.append(Window(offset, end, len(rows)))
        for first, last, text in rows:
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
            if len(result.records) >= MAX_RECORDS or size > MAX_BYTES:
                raise ValueError("too many speech results")
            result.records.append(record)
    return result
