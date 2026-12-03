"""通过公开调度入口验收工具授权、参数、执行和固定差异。"""

import asyncio
import json
from collections.abc import AsyncGenerator, Callable
from dataclasses import replace
from pathlib import Path

import pytest

from reviewguard.bootstrap import build_review_tools
from reviewguard.schemas.model import ToolCall
from reviewguard.schemas.tool import ToolArguments, ToolErrorCode, ToolResult
from reviewguard.tools.git import GitRepository
from reviewguard.tools.registry import ReadOnlyTool, ToolRegistry
from reviewguard.tools.snapshot_diff import READ_DIFF_PERMISSION


class SampleArguments(ToolArguments):
    count: int


def _tool(
    handler: Callable[[SampleArguments], AsyncGenerator[str, None]],
    *,
    max_output_bytes: int = 64,
    timeout_seconds: float = 1,
) -> ReadOnlyTool[SampleArguments]:
    return ReadOnlyTool(
        name="sample",
        description="Return synthetic content",
        permission="read_sample",
        arguments=SampleArguments,
        handler=handler,
        max_output_bytes=max_output_bytes,
        timeout_seconds=timeout_seconds,
    )


def test_dispatch_validates_authorization_and_strict_arguments() -> None:
    # 用同一调度入口覆盖工具授权和严格的参数校验，并核对无效请求不会执行处理器。
    invocations = []

    async def sample(arguments: SampleArguments) -> AsyncGenerator[str, None]:
        invocations.append(arguments.count)
        yield "样本" * arguments.count

    async def exercise() -> None:
        tool = _tool(sample)
        registry = ToolRegistry(permissions=frozenset({"read_sample"}))
        registry.register(tool)
        registry.register(replace(tool, name="restricted", permission="other"))
        with pytest.raises(ValueError, match="已注册"):
            registry.register(tool)

        (definition,) = registry.definitions()
        assert definition.name == "sample"
        assert definition.parameters["additionalProperties"] is False
        assert definition.parameters["required"] == ["count"]

        cases = [
            ("unknown", {"count": 1}, ToolErrorCode.UNKNOWN_TOOL),
            ("restricted", {"count": 1}, ToolErrorCode.PERMISSION_DENIED),
            (
                "restricted",
                {"count": 1, "permission": "other"},
                ToolErrorCode.PERMISSION_DENIED,
            ),
            ("sample", [], ToolErrorCode.INVALID_ARGUMENTS),
            ("sample", {}, ToolErrorCode.INVALID_ARGUMENTS),
            ("sample", {"count": "1"}, ToolErrorCode.INVALID_ARGUMENTS),
            ("sample", {"count": True}, ToolErrorCode.INVALID_ARGUMENTS),
            ("sample", {"count": 1, "extra": 2}, ToolErrorCode.INVALID_ARGUMENTS),
        ]
        for index, (name, arguments, error) in enumerate(cases):
            call_id = f"rejected-{index}"
            assert await registry.dispatch(
                ToolCall(call_id, name, arguments)
            ) == ToolResult(call_id, name, error=error)
        assert invocations == []
        assert await registry.dispatch(
            ToolCall("accepted", "sample", {"count": 2})
        ) == ToolResult("accepted", "sample", content="样本样本")
        assert invocations == [2]

    asyncio.run(exercise())


@pytest.mark.parametrize(
    ("limit", "content", "truncated"),
    [(3, "a", True), (5, "a汉b", False), (6, "a汉b", False)],
)
def test_output_respects_utf8_limit_and_closes_handler(
    limit: int, content: str, truncated: bool
) -> None:
    # 让多字节文本触及输出上限，核对截断后 UTF-8 仍可解码，且处理器已关闭。
    closed = False

    async def sample(_: SampleArguments) -> AsyncGenerator[str, None]:
        nonlocal closed
        try:
            yield "a"
            yield "汉b"
        finally:
            closed = True

    registry = ToolRegistry(permissions=frozenset({"read_sample"}))
    registry.register(_tool(sample, max_output_bytes=limit))
    result = asyncio.run(registry.dispatch(ToolCall("1", "sample", {"count": 1})))

    assert result == ToolResult("1", "sample", content=content, truncated=truncated)
    assert closed


def test_timeout_closes_handler_and_omits_partial_content() -> None:
    # 让处理器在产生部分输出后超时，核对调度释放资源并丢弃不完整内容。
    closed = False

    async def sample(_: SampleArguments) -> AsyncGenerator[str, None]:
        nonlocal closed
        try:
            yield "partial"
            await asyncio.Future()
        finally:
            closed = True

    registry = ToolRegistry(permissions=frozenset({"read_sample"}))
    registry.register(_tool(sample, timeout_seconds=0.02))
    result = asyncio.run(registry.dispatch(ToolCall("1", "sample", {"count": 1})))

    assert result == ToolResult("1", "sample", error=ToolErrorCode.TIMEOUT)
    assert closed


def test_caller_cancellation_propagates_and_closes_handler() -> None:
    # 在调度执行期间取消调用方任务，核对取消向上传播且处理器完成清理。
    async def exercise() -> None:
        started = asyncio.Event()
        closed = asyncio.Event()

        async def sample(_: SampleArguments) -> AsyncGenerator[str, None]:
            try:
                started.set()
                yield "partial"
                await asyncio.Future()
            finally:
                closed.set()

        registry = ToolRegistry(permissions=frozenset({"read_sample"}))
        registry.register(_tool(sample))
        task = asyncio.create_task(
            registry.dispatch(ToolCall("1", "sample", {"count": 1}))
        )
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert closed.is_set()

    asyncio.run(exercise())


def test_handler_failure_does_not_expose_exception_or_partial_content() -> None:
    # 让处理器先产生输出再失败，核对返回结果不暴露异常详情和部分内容。
    async def sample(_: SampleArguments) -> AsyncGenerator[str, None]:
        yield "partial"
        raise RuntimeError("private exception detail")

    registry = ToolRegistry(permissions=frozenset({"read_sample"}))
    registry.register(_tool(sample))
    result = asyncio.run(registry.dispatch(ToolCall("1", "sample", {"count": 1})))

    assert result == ToolResult("1", "sample", error=ToolErrorCode.EXECUTION_FAILED)


def test_assembled_get_diff_reads_only_the_captured_snapshot(
    repository_path: Path, git_command: Callable[..., bytes]
) -> None:
    # 采集快照后再修改仓库，确认已装配的 get_diff 只读取先前固定的差异。
    path = repository_path / "sample.txt"
    path.write_text("捕获的版本\n")
    git_command("add", "sample.txt")
    diff = GitRepository(repository_path).capture_staged()
    path.write_text("捕获后修改的版本\n")
    git_command("add", "sample.txt")
    call = ToolCall("diff-1", "get_diff", {})

    restricted = build_review_tools(diff, permissions=frozenset())
    assert restricted.definitions() == ()
    assert (
        asyncio.run(restricted.dispatch(call)).error is ToolErrorCode.PERMISSION_DENIED
    )

    registry = build_review_tools(diff, permissions=frozenset({READ_DIFF_PERMISSION}))
    assert [definition.name for definition in registry.definitions()] == ["get_diff"]
    assert (
        asyncio.run(
            registry.dispatch(ToolCall("diff-2", "get_diff", {"ref": "HEAD"}))
        ).error
        is ToolErrorCode.INVALID_ARGUMENTS
    )

    result = asyncio.run(registry.dispatch(call))
    assert result.call_id == "diff-1"
    assert result.error is None and not result.truncated
    assert result.content is not None
    source, file, *lines = map(json.loads, result.content.splitlines())
    assert source == {
        "base": {"commit_id": diff.base.commit_id},
        "head": {"tree_id": diff.head.tree_id},
    }
    assert file["head_path"] == "sample.txt"
    assert [line["text"] for line in lines if line["head_line"] == 1] == ["捕获的版本"]
