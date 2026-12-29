"""Drive the real Moss.transcribe loop with scripted single-sequence generation."""

import io
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import MagicMock

from modules.asr import processor
from modules.asr.moss import Moss
from modules.asr.quality import Reason, WindowError
from modules.common.pcm import RATE

SECOND = b"\x01\x02" * RATE
PROMPT = [42] * 128  # Would trip the token rule if ever included in a check.


class Sequence:
    def __init__(self, tokens: list[int], reads: list[int]):
        self.tokens = tokens
        self.reads = reads

    @property
    def shape(self) -> tuple[int, int]:
        return (1, len(self.tokens))

    def __getitem__(self, key: tuple[int, slice]) -> Sequence:
        assert key == (0, slice(len(PROMPT), None))
        return Sequence(self.tokens[key[1]], self.reads)

    def tolist(self) -> list[int]:
        self.reads.append(len(self.tokens))
        return self.tokens


class ScriptedMoss(Moss):
    def __init__(self, *scripts: str):
        self.scripts = iter(scripts)
        self.reads: list[int] = []
        self.lengths: list[int] = []
        self.torch = MagicMock()
        self.prompt = "synthetic"
        self.processor = MagicMock()
        self.processor.return_value.to.return_value = {
            "input_ids": Sequence(PROMPT, self.reads)
        }
        self.processor.tokenizer.decode.side_effect = self.decode
        self.model = MagicMock()
        self.model.generation_config.eos_token_id = 0
        self.model.generate.side_effect = self.generate

    @staticmethod
    def decode(tokens: list[int], *, skip_special_tokens: bool) -> str:
        assert skip_special_tokens
        return "".join(chr(t) for t in tokens if t)

    def generate(
        self,
        input_ids: Sequence,
        max_new_tokens: int,
        do_sample: bool,
        stopping_criteria: list[Any],
    ) -> Sequence:
        assert not do_sample and "_cache" not in vars(self.model)
        self.model._cache = object()
        (stop,) = stopping_criteria
        output = Sequence(input_ids.tokens.copy(), self.reads)
        for token in map(ord, next(self.scripts)[:max_new_tokens]):
            output.tokens.append(token)
            if stop(output, None) or not token:
                break
        self.lengths.append(len(output.tokens) - len(PROMPT))
        return output


class GenerationTests(IsolatedAsyncioTestCase):
    def test_loop_stops_before_budget_and_only_reads_at_checkpoints(self) -> None:
        empty = "".join(f"[{i}][S01][{i + 1}]" for i in range(24))
        for script, reason, count in (
            ("abcdef" * 200, Reason.TOKEN_LOOP, 128),
            (empty, Reason.STRUCTURE_LOOP, 192),
            ("[0][S01]" + "你好！" * 24 + "你好？" * 24, Reason.TEXT_LOOP, 128),
        ):
            with self.subTest(reason=reason):
                model = ScriptedMoss(script)
                with self.assertRaises(WindowError) as error:
                    model.transcribe(SECOND * 30)
                self.assertEqual(error.exception.reason, reason)
                self.assertEqual(model.lengths, [count])
                self.assertEqual(model.reads, list(range(64, count + 1, 64)))
                self.assertNotIn("_cache", vars(model.model))

    def test_ordinary_speech_eos_and_final_checks(self) -> None:
        text = (
            "[0][S01]对，对，我，我明白了。Yes！[1][1][S02]你明天有时间吗？[2]".ljust(
                127
            )
        )
        model = ScriptedMoss(
            text + "\0", "x" * 96 + "\0", "x" * 95 + "\0", "abc", "ab" * 47 + "cd" * 17
        )
        self.assertEqual(model.transcribe(SECOND * 30), text)
        self.assertEqual(model.reads, [64, 128, 128])
        with self.assertRaisesRegex(WindowError, "token_repetition"):
            model.transcribe(SECOND)
        self.assertEqual(model.transcribe(SECOND), "x" * 95)
        with self.assertRaisesRegex(WindowError, "invalid_output"):
            model.transcribe(SECOND)
        with self.assertRaisesRegex(WindowError, "token_limit"):
            model.transcribe(SECOND)
        self.assertNotIn("_cache", vars(model.model))

    async def test_partial_early_stop_never_publishes_prefix_or_retries(self) -> None:
        model = ScriptedMoss(
            "[0][S01]first[1]\0",
            "[0][S01]discard[1]" + "".join(f"[1][S02]第{i}段[2]" for i in range(20)),
            "[0][S01]last[1]\0",
        )

        async def recognize(blocks: list[bytes]) -> list[str | Reason]:
            return [
                r.reason if r.reason is not None else r.text or ""
                for r in model.transcribe_batch(blocks)
            ]

        result = await processor.process(
            io.BytesIO(SECOND * 65),
            RATE * 65,
            datetime(2026, 1, 1, tzinfo=UTC),
            recognize,
            batch_size=1,
        )
        self.assertEqual(len(model.lengths), 3)
        self.assertEqual(model.lengths[1], 128)
        partial = result.for_core(timedelta(seconds=65))
        self.assertEqual(
            [r["data"]["text"] for r in partial.records], ["first", "last"]
        )
        self.assertEqual(
            partial.coverage,
            {
                "succeeded_units": 2,
                "failed_units": 1,
                "gaps_truncated": False,
                "gaps": [
                    {
                        "start_ms": 29940,
                        "end_ms": 59880,
                        "reason": "structure_repetition",
                    }
                ],
            },
        )


class PrefixTests(TestCase):
    def test_ambiguous_timestamp_is_not_a_committed_turn(self) -> None:
        ambiguous = "[0][S01]对[1]" * 3 + "[0][S02][1]"
        valid = ambiguous + "是编号，不是时间。[2]"
        for i in range(len(valid) + 1):
            processor.check_prefix(valid[:i], 2 * RATE)
        self.assertEqual(
            processor.parse(valid, SECOND * 2)[-1][2], "[1]是编号，不是时间。"
        )
        with self.assertRaisesRegex(WindowError, "structure_repetition"):
            processor.check_prefix(ambiguous + "[1][S01]", 2 * RATE)

    def test_repetition_across_turns_and_unfinished_words(self) -> None:
        first = "[0][S01]" + "Ab。" * 20 + "[1][1][S02]"
        processor.check_prefix(first + "aB " * 11 + "a[2]", 2 * RATE)
        with self.assertRaisesRegex(WindowError, "text_repetition"):
            processor.check_prefix(first + "aB " * 12, 2 * RATE)
        for raw in ("[", "[0][S01]", "[1][S01][0][1][S02]", "[0][S01]好[1][2][S"):
            processor.check_prefix(raw, 2 * RATE)
            with self.assertRaises(WindowError):
                processor.parse(raw, SECOND * 2)
