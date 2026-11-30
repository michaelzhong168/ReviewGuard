"""以并发上限和总超时执行一批异步操作。"""

import asyncio
import math
from collections.abc import Awaitable, Callable, Sequence


async def run_bounded[T](
    operations: Sequence[Callable[[], Awaitable[T]]],
    *,
    max_concurrency: int,
    timeout: float,
) -> list[T]:
    """按输入顺序返回结果，并在退出前等待所有子任务结束。

    操作工厂在取得并发许可后才会调用。有限正数超时以秒为单位，
    涵盖整个批次的排队和执行时间。操作应配合取消，清理可能超过截止时间。

    批次超时抛出 TimeoutError，调用方取消传播 CancelledError。
    普通操作异常由任务组汇总为 ExceptionGroup。
    """
    if not isinstance(max_concurrency, int) or max_concurrency < 1:
        raise ValueError("并发上限必须为正整数")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("超时必须为有限正数")

    slots = asyncio.Semaphore(max_concurrency)

    async def run_operation(operation: Callable[[], Awaitable[T]]) -> T:
        async with slots:
            return await operation()

    async with asyncio.timeout(timeout):
        async with asyncio.TaskGroup() as group:
            tasks = [
                group.create_task(run_operation(operation)) for operation in operations
            ]

    return [task.result() for task in tasks]
