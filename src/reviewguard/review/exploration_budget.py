"""单次 Agent 探索的预算和可公开的用量。"""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class ExplorationBudget:
    """None 表示对应限额由调用方省略。零额度禁止相应调用。"""

    max_tool_calls: int | None = None
    max_context_bytes: int | None = None
    timeout_seconds: float | None = None

    def __post_init__(self) -> None:
        for limit in (self.max_tool_calls, self.max_context_bytes):
            if limit is not None and (type(limit) is not int or limit < 0):
                raise ValueError("工具调用量和上下文上限必须为非负整数")
        seconds = self.timeout_seconds
        if seconds is not None and (
            type(seconds) not in (int, float)
            or not math.isfinite(seconds)
            or seconds <= 0
        ):
            raise ValueError("探索超时必须为有限正数")


@dataclass(frozen=True)
class ExplorationUsage:
    """记录已启动的工具调度数和已接收的上下文 JSON 字节数。"""

    tool_calls_started: int
    context_bytes: int
