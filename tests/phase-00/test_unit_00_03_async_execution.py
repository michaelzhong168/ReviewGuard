"""验证批量异步执行的并发限制、顺序和清理行为。"""

import asyncio
from typing import Never

import pytest

from reviewguard.review.concurrency import run_bounded


def test_limits_concurrency_and_returns_results_in_input_order() -> None:
    # 让任务实际重叠并错开完成顺序，分别核对并发上限和返回顺序。
    async def scenario() -> None:
        first_started = asyncio.Event()
        second_started = asyncio.Event()
        finish_second = asyncio.Event()
        third_finished = asyncio.Event()
        completed: list[str] = []

        async def first() -> str:
            first_started.set()
            await third_finished.wait()
            completed.append("first")
            return "first"

        async def second() -> str:
            await first_started.wait()
            second_started.set()
            await finish_second.wait()
            completed.append("second")
            return "second"

        async def third() -> str:
            assert completed == ["second"]
            completed.append("third")
            third_finished.set()
            return "third"

        batch = asyncio.create_task(
            run_bounded([first, second, third], max_concurrency=2, timeout=1)
        )
        await asyncio.wait_for(second_started.wait(), timeout=1)
        finish_second.set()
        assert await batch == ["first", "second", "third"]
        assert completed == ["second", "third", "first"]

    asyncio.run(scenario())


def test_timeout_cleans_started_operations_and_skips_waiting_factory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 让已启动的任务占满并发名额，核对超时后的清理以及排队任务未启动。
    async def scenario() -> None:
        loop = asyncio.get_running_loop()
        clock = loop.time
        elapsed = 0
        monkeypatch.setattr(loop, "time", lambda: clock() + elapsed)
        started: set[int] = set()
        cleaned: set[int] = set()
        blocked = asyncio.Event()

        async def operation(index: int) -> None:
            nonlocal elapsed
            started.add(index)
            if len(started) == 2:
                elapsed = 2
            try:
                await blocked.wait()
            finally:
                await asyncio.sleep(0)
                cleaned.add(index)

        def waiting_factory() -> Never:
            pytest.fail("超时时不应调用仍在排队的工厂")

        with pytest.raises(TimeoutError):
            await run_bounded(
                [lambda: operation(1), lambda: operation(2), waiting_factory],
                max_concurrency=2,
                timeout=1,
            )
        assert started == cleaned == {1, 2}

    asyncio.run(scenario())


def test_caller_cancellation_waits_for_async_cleanup() -> None:
    # 从外部取消批次，核对任务的异步清理先于取消结果返回。
    async def scenario() -> None:
        started = asyncio.Event()
        cleaning = asyncio.Event()
        finish_cleanup = asyncio.Event()
        cleaned = asyncio.Event()

        async def operation() -> None:
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                cleaning.set()
                await finish_cleanup.wait()
                cleaned.set()

        batch = asyncio.create_task(
            run_bounded([operation], max_concurrency=1, timeout=1)
        )
        await asyncio.wait_for(started.wait(), timeout=1)
        batch.cancel()
        await asyncio.wait_for(cleaning.wait(), timeout=1)
        assert not batch.done()
        finish_cleanup.set()
        with pytest.raises(asyncio.CancelledError):
            await batch
        assert cleaned.is_set()

    asyncio.run(scenario())


def test_operation_failure_cancels_and_cleans_its_peer() -> None:
    # 让一个任务失败，核对同批任务也被取消并完成清理。
    async def scenario() -> None:
        started = asyncio.Event()
        cleaned = asyncio.Event()
        failure = RuntimeError("operation failed")

        async def peer() -> None:
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                cleaned.set()

        async def failing_operation() -> None:
            await started.wait()
            raise failure

        with pytest.raises(ExceptionGroup) as raised:
            await run_bounded([peer, failing_operation], max_concurrency=2, timeout=1)
        assert raised.value.exceptions == (failure,)
        assert cleaned.is_set()

    asyncio.run(scenario())


def test_empty_batch_returns_empty_results() -> None:
    # 空任务列表可以直接返回空结果。
    assert asyncio.run(run_bounded([], max_concurrency=1, timeout=1)) == []


@pytest.mark.parametrize(
    ("max_concurrency", "timeout"),
    [(0, 1), (1, 0), (1, float("inf")), (1, float("nan"))],
)
def test_rejects_invalid_limits(max_concurrency: int, timeout: float) -> None:
    # 用参数化输入覆盖无效的并发数和超时时间。
    with pytest.raises(ValueError):
        asyncio.run(run_bounded([], max_concurrency=max_concurrency, timeout=timeout))
