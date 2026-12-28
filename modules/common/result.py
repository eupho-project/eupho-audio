"""一次任务的候选记录与可选的部分成功说明；不跨任务保存。"""

from dataclasses import dataclass
from typing import Any, TypedDict


class Gap(TypedDict):
    start_ms: int
    end_ms: int
    reason: str


class Coverage(TypedDict):
    succeeded_units: int
    failed_units: int
    gaps: list[Gap]
    gaps_truncated: bool


@dataclass(frozen=True)
class InferenceResult:
    records: list[dict[str, Any]]
    coverage: Coverage | None = None
