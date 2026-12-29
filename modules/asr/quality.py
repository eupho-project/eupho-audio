"""窗口级故障和保守的循环检测；不纠正或截短转写正文。"""

from collections.abc import Sequence
from enum import StrEnum


class Reason(StrEnum):
    TOKEN_LIMIT = "token_limit"
    TOKEN_LOOP = "token_repetition"
    STRUCTURE_LOOP = "structure_repetition"
    TEXT_LOOP = "text_repetition"
    TIMESTAMP = "invalid_timestamp"
    OUTPUT = "invalid_output"
    TIMEOUT = "timeout"
    INFERENCE = "inference_error"


class WindowError(Exception):
    """Only failures attributable to the current model window are recoverable."""

    def __init__(self, reason: Reason):
        super().__init__(reason.value)
        self.reason = reason


def _loop(seq: Sequence[int] | str, *, copies: int, minimum: int) -> bool:
    # Exact tandem repeats, at any offset, with a bounded search over periods.
    if len(seq) < minimum:
        return False
    for period in range(1, min(96, len(seq) // copies) + 1):
        required = max(minimum, period * copies) - period
        matched = 0
        for index in range(period, len(seq)):
            if seq[index] != seq[index - period]:
                matched = 0
            else:
                matched += 1
                if matched >= required:
                    return True
    return False


def check_token_loop(ids: list[int]) -> None:
    if _loop(ids, copies=4, minimum=96):
        raise WindowError(Reason.TOKEN_LOOP)


def check_tokens(ids: list[int], eos: int, budget: int) -> None:
    ended = bool(ids) and ids[-1] == eos
    check_token_loop(ids[:-1] if ended else ids)
    if not ended:
        raise WindowError(Reason.TOKEN_LIMIT if len(ids) >= budget else Reason.OUTPUT)


def check_text(parts: list[str]) -> None:
    # Ignore differences in punctuation, whitespace, case and turn boundaries for
    # detection only. The original text, including short repetitions, is retained.
    normalized = "".join(c for c in "".join(parts).casefold() if c.isalnum())
    if _loop(normalized, copies=6, minimum=64):
        raise WindowError(Reason.TEXT_LOOP)
