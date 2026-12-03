"""收集单次审查的脱敏模型与工具调用时序。"""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from time import time_ns
from typing import Literal

Phase = Literal["model", "tool"]


@dataclass
class Call:
    """仅包含调用类别、时刻和结果。"""

    phase: Phase
    started_ns: int
    ended_ns: int = 0
    failed: bool = False


_calls: ContextVar[list[Call] | None] = ContextVar("review_calls", default=None)


@contextmanager
def collect_calls() -> Iterator[list[Call]]:
    """在当前运行及其异步子任务中收集调用时序。"""
    calls: list[Call] = []
    token = _calls.set(calls)
    try:
        yield calls
    finally:
        _calls.reset(token)


@contextmanager
def observe_call(phase: Phase) -> Iterator[Call | None]:
    """捕获完成、显式错误或中断，省略调用参数和内容。"""
    calls = _calls.get()
    if calls is None:
        yield None
        return
    call = Call(phase, time_ns())
    calls.append(call)
    try:
        yield call
    except BaseException:
        call.failed = True
        raise
    finally:
        call.ended_ns = max(call.started_ns, time_ns())
