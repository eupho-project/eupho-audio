"""Offline synthetic Ascend trial. Never read recordings or submit processor tasks."""

import argparse
import hashlib
import os
import re
import resource
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, NamedTuple
from unittest.mock import patch

from modules.asr.moss import Moss
from modules.asr.processor import parse
from modules.asr.quality import WindowError
from modules.asr.worker import environment


def fixtures(seconds: int) -> tuple[list[bytes], list[str]]:
    phrases = [
        "What time should we meet tomorrow",
        "I will be at the station around eight in the morning",
        "Let us go for a walk in the park and then have lunch at the new restaurant",
        "After that I might take the bus to the library",
        "Please bring the blue notebook and a bottle of water",
        "Did you leave the keys on the table",
        "The weather report says it will be sunny this afternoon",
        "Yes I think that sounds like a good idea",
    ]
    parts = [
        subprocess.check_output(
            [
                "/usr/bin/ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"flite=text={s}:voice={v}",
                "-ar",
                "16000",
                "-ac",
                "1",
                "-f",
                "s16le",
                "-",
            ],
            timeout=10,
        )
        for v in ("rms", "slt")
        for s in phrases
    ]
    clips: list[bytes] = []
    expected: list[str] = []
    for i in range(16):
        limit = 32000 * (seconds - i % 4)
        audio = bytearray()
        sentences: list[str] = []
        for j in range(8):
            piece = parts[(i + j) % 16]
            if len(audio) + len(piece) > limit:
                break
            sentences.append(phrases[(i + j) % 8])
            audio.extend(piece + bytes(16000))
        clips.append(bytes(audio[:limit]).ljust(limit, b"\0"))
        expected.append(" ".join(sentences))
    assert len(set(clips)) == 16
    return clips, expected


class Result(NamedTuple):
    raw: str | None
    reason: str | None
    words: list[str]
    times: list[tuple[int, int]]
    tokens: int


def run(m: Moss, clips: list[bytes], size: int) -> list[Result]:
    npu = m.torch.npu
    npu.synchronize()
    npu.reset_peak_memory_stats()
    times: list[tuple[float, float, float]] = []
    out: list[Result] = []
    begin = time.perf_counter()
    cpu = time.process_time()
    stamp: list[float] = []
    for offset in range(0, len(clips), size):
        group = clips[offset : offset + size]
        if npu.mem_get_info(0)[0] < 12 << 30 or os.getloadavg()[0] > 145:
            raise RuntimeError("resource floor")
        started = time.perf_counter()
        stamp.clear()

        def marker(layer: Any, *args: Any) -> None:
            if len(stamp) < 2:
                npu.synchronize()
                stamp.append(time.perf_counter())

        enc = m.model.model.whisper_encoder.register_forward_hook(marker)
        gen = m.model.register_forward_hook(marker)
        try:
            raw = m.transcribe_batch(group)
        finally:
            enc.remove()
            gen.remove()
        for (text, failure, count), pcm in zip(raw, group, strict=True):
            reason = failure.value if failure is not None else None
            rows: list[tuple[int, int, str]] = []
            if text is not None:
                try:
                    rows = parse(text, pcm)
                except WindowError as ex:
                    reason = ex.reason.value
            out.append(
                Result(text, reason, [r[2] for r in rows], [r[:2] for r in rows], count)
            )
        npu.synchronize()
        end = time.perf_counter()
        assert len(stamp) == 2 and "_cache" not in vars(m.model)
        times.append((stamp[0] - started, stamp[1] - stamp[0], end - stamp[1]))
    wall = time.perf_counter() - begin
    print(
        "B",
        size,
        "s",
        round(wall, 3),
        "x",
        round(sum(map(len, clips)) / 32000 / wall, 2),
        "CPU_s",
        round(time.process_time() - cpu, 2),
        "rssMiB",
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
        "peakMiB",
        npu.max_memory_allocated() // 1048576,
        "reservedMiB",
        npu.max_memory_reserved() // 1048576,
        "stages",
        [round(sum(x), 3) for x in zip(*times)],
        "rows",
        [len(o.words) if not o.reason else o.reason for o in out],
        "tokens",
        [o.tokens for o in out],
        flush=True,
    )
    return out


def edits(expected: list[str], actual: list[str]) -> int:
    last = list(range(len(actual) + 1))
    for i, word in enumerate(expected, 1):
        row = [i]
        for j, other in enumerate(actual, 1):
            row.append(min(row[-1] + 1, last[j] + 1, last[j - 1] + int(word != other)))
        last = row
    return last[-1]


def compare(
    ref: list[Result], obs: list[Result], expected: list[str], clips: list[bytes]
) -> None:
    errors = total = unaligned = 0
    shifts: list[float] = []
    for x, y, s in zip(ref, obs, expected, strict=True):
        words = re.findall("[a-z]+", s.lower())
        errors += edits(words, re.findall("[a-z]+", " ".join(y.words).lower()))
        total += len(words)
        if x.words == y.words and not x.reason and not y.reason:
            shifts.extend(
                abs(a - b) / 16
                for t, u in zip(x.times, y.times, strict=True)
                for a, b in zip(t, u, strict=True)
            )
        else:
            unaligned += 1
    print(
        "accepted_s",
        sum(len(c) / 32000 for c, r in zip(clips, obs, strict=True) if not r.reason),
        "sentences",
        sum(len(o.words) for o in obs),
        "word_edits",
        errors,
        "/",
        total,
        "unpaired_clips",
        unaligned,
        "changed_endpoints",
        sum(n > 0 for n in shifts),
        "max_shift_ms",
        max(shifts, default=0),
        "time",
        time.strftime("%T"),
        flush=True,
    )


def verify_stops(m: Moss, clips: list[bytes]) -> None:
    """Force mixed outcomes through the real Transformers sampling loop."""
    encode = m.processor.tokenizer.encode
    eos = m.model.generation_config.eos_token_id
    scripts: list[list[int]] = [
        encode("[0][S01]yes[1]", add_special_tokens=False) + [eos],
        encode(" no" * 400, add_special_tokens=False),
        encode(
            "".join(f"[{k / 10:.2f}][S01][{(k + 1) / 10:.2f}]" for k in range(45)),
            add_special_tokens=False,
        ),
        list(range(3000, 4000)),
        encode(
            "[0][S01]" + "".join(f"well {i} " for i in range(80)) + "[9]",
            add_special_tokens=False,
        )
        + [eos],
    ]
    step = 0

    def force(input_ids: Any, scores: Any) -> Any:
        nonlocal step
        scores.fill_(float("-inf"))
        for i, seq in enumerate(scripts):
            scores[i, seq[min(step, len(seq) - 1)]] = 0
        step += 1
        return scores

    generate = m.model.generate

    def controlled(**kwargs: Any) -> Any:
        return generate(**kwargs, logits_processor=[force])

    with patch.object(m.model, "generate", controlled):
        results = m.transcribe_batch(
            [clips[0][:32000], clips[1], clips[2], clips[3][:32000], clips[0]]
        )
    assert [r[1] for r in results] == [
        None,
        "token_repetition",
        "structure_repetition",
        "token_limit",
        None,
    ]
    assert all(r[0] is None for r in results[1:4])
    assert [r[2] for r in results[1:4]] == [128, 192, 128]
    assert results[0][0] == "[0][S01]yes[1]" and results[4][2] == step > 192
    assert "_cache" not in vars(m.model)
    print("stop probe", [(r[1], r[2]) for r in results], flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seconds", type=int, default=15)
    p.add_argument("--count", type=int, default=16)
    p.add_argument("--sizes", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    p.add_argument("--verify-stops", action="store_true")
    p.add_argument("--check-order", action="store_true")
    args = p.parse_args()
    if (
        not __debug__
        or os.getuid() == 0
        or not 10 <= args.seconds <= 30
        or not 1 <= args.count <= 16
    ):
        p.error("requires non-root, assertions enabled, 10-30 seconds and 1-16 windows")
    if (
        args.sizes[0] != 1
        or len(args.sizes) > 6
        or any(s not in (1, 2, 4, 8, 16) or s > args.count for s in args.sizes)
    ):
        p.error("start with reference size 1; choose sizes up to the number of windows")
    if args.verify_stops and (args.seconds < 15 or args.count < 4):
        p.error("stop probe requires at least 4 windows and --seconds >= 15")
    clips, expected = fixtures(args.seconds)
    clips = clips[: args.count]
    expected = expected[: args.count]
    print(
        "PCM",
        sum(map(len, clips)) / 32000,
        hashlib.sha256(b"".join(clips)).hexdigest(),
        flush=True,
    )
    t = time.perf_counter()
    m = Moss()
    print(
        "loaded",
        round(time.perf_counter() - t, 2),
        m.torch.npu.get_device_name(),
        m.processor.tokenizer.pad_token_id,
        m.model.generation_config.eos_token_id,
    )
    print("warmup")
    run(m, clips[:1], 1)
    if args.verify_stops:
        verify_stops(m, clips)
    ref = None
    largest_group = max(args.sizes)
    for size in args.sizes:
        obs = run(m, clips, size)
        if ref is None:
            ref = obs
        if size == largest_group and args.check_order:
            print("reversed input vs same batch size")
            reversed_obs = run(m, clips[::-1], size)[::-1]
            compare(obs, reversed_obs, expected, clips)
            print(
                "order-sensitive rows",
                [
                    i
                    for i, (x, y) in enumerate(zip(obs, reversed_obs, strict=True))
                    if x != y
                ],
            )
            print("original order vs serial")
        compare(ref, obs, expected, clips)
        print(
            "diff raw / status / words / timing",
            [
                [
                    i
                    for i, (x, y) in enumerate(zip(ref, obs, strict=True))
                    if x[field] != y[field]
                ]
                for field in range(4)
            ],
            flush=True,
        )


def launch() -> None:
    # Use the same offline environment as the worker. The temporary home, logs
    # and HF code cache live outside the module cache and the source checkout.
    cache = Path(os.environ["TENON_MODULE_CACHE"]).resolve(strict=True)
    root = Path(__file__).resolve().parents[1]
    with TemporaryDirectory(dir="/var/tmp", prefix="eupho-asr-bench-") as tmp:
        subprocess.run(
            [
                cache / "npu-venv/bin/python",
                "-IBu",
                "-c",
                "import sys;sys.path.insert(0,sys.argv.pop(1));from tests.asr_batch import main;main()",
                root,
                *sys.argv[1:],
            ],
            cwd=tmp,
            env=environment(cache, Path(tmp)),
            timeout=660,
            check=True,
            stdin=subprocess.DEVNULL,
        )


if __name__ == "__main__":
    launch()
