"""从 Agent 公开入口验证预算、停止诊断和部分结果。"""

import asyncio
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from reviewguard.agents import ExplorationBudget, run_agent_loop
from reviewguard.agents.agent_loop import AgentLoopResult, AgentModel
from reviewguard.schemas.model import AssistantMessage, ModelTurn, ToolCall
from reviewguard.schemas.tool import ToolArguments, ToolErrorCode
from reviewguard.tools.git import GitCancelledError, GitRepository
from reviewguard.tools.registry import ReadOnlyTool, ToolRegistry
from reviewguard.tools.snapshot_files import query_snapshot

UNLIMITED = ExplorationBudget()
DONE = ModelTurn(AssistantMessage('{"findings":[]}'), "stop", None)


def ask(*names: str) -> ModelTurn:
    calls = tuple(ToolCall(str(i), name, {}) for i, name in enumerate(names))
    return ModelTurn(AssistantMessage(None, calls), "tool_calls", None)


def registry_with(
    reader: Callable[[ToolArguments], AsyncIterator[str]],
) -> ToolRegistry:
    registry = ToolRegistry(permissions=frozenset({"read"}))
    registry.register(
        ReadOnlyTool("read", "读取合成内容", "read", ToolArguments, reader, 1024, 30)
    )
    return registry


async def explore(
    model: AgentModel,
    registry: ToolRegistry,
    budget: ExplorationBudget = UNLIMITED,
    cancel_event: asyncio.Event | None = None,
) -> AgentLoopResult:
    return await run_agent_loop(
        system_prompt="返回审查结果",
        prompt="核对合成内容",
        model=model,
        registry=registry,
        max_steps=5,
        budget=budget,
        cancel_event=cancel_event,
    )


def test_tool_limit_counts_failed_calls_across_rounds() -> None:
    executions = 0

    async def reader(_arguments: ToolArguments) -> AsyncIterator[str]:
        nonlocal executions
        executions += 1
        if executions == 1:
            raise RuntimeError("private diagnostic")
        yield "sample"

    model = AsyncMock(side_effect=[ask("read"), ask("read", "read")])
    result = asyncio.run(
        explore(model, registry_with(reader), ExplorationBudget(max_tool_calls=2))
    )

    assert result.status == "tool_call_limit"
    assert result.findings is None
    assert result.model_steps == model.await_count == 2
    assert result.usage.tool_calls_started == executions == 2
    summary = result.history.summary()
    assert summary.tool_result_count == 2
    assert summary.pending_tool_call_count == 1
    assert summary.tool_error_counts == {ToolErrorCode.EXECUTION_FAILED: 1}
    assert "private diagnostic" not in result.history.model_dump_json()


def test_context_limit_keeps_result_without_sending_another_request() -> None:
    async def reader(_arguments: ToolArguments) -> AsyncIterator[str]:
        yield "样本" * 200

    registry = registry_with(reader)
    first_turn = ask("read", "read")
    baseline = asyncio.run(
        explore(
            AsyncMock(return_value=first_turn),
            registry,
            ExplorationBudget(max_tool_calls=0),
        )
    )
    model = AsyncMock(return_value=first_turn)
    result = asyncio.run(
        explore(
            model,
            registry,
            ExplorationBudget(max_context_bytes=baseline.usage.context_bytes),
        )
    )

    assert result.status == "context_limit"
    assert model.await_count == result.usage.tool_calls_started == 1
    assert result.history.summary().tool_result_count == 1
    assert result.history.summary().pending_tool_call_count == 1
    assert result.usage.context_bytes > baseline.usage.context_bytes


def test_initial_context_zero_limit_starts_no_call() -> None:
    model = AsyncMock(return_value=DONE)
    result = asyncio.run(
        explore(
            model,
            ToolRegistry(permissions=frozenset()),
            ExplorationBudget(max_context_bytes=0),
        )
    )
    model.assert_not_awaited()
    assert result.status == "context_limit"
    assert result.model_steps == 0
    assert result.history.summary().message_count == 2


@pytest.mark.parametrize("operation", ["model", "tool"])
@pytest.mark.parametrize("stop", ["timeout", "cancelled", "task_cancelled"])
def test_interruption_preserves_finished_work(operation: str, stop: str) -> None:
    async def scenario() -> None:
        started = asyncio.Event()
        cleaned = asyncio.Event()
        cancel_event = asyncio.Event()

        async def wait_for_interrupt() -> None:
            started.set()
            try:
                await asyncio.Future()
            finally:
                cleaned.set()

        executions = 0

        async def reader(_arguments: ToolArguments) -> AsyncIterator[str]:
            nonlocal executions
            executions += 1
            if executions == 2:
                await wait_for_interrupt()
            yield "sample"

        async def interrupted_model(*_args: object) -> ModelTurn:
            await wait_for_interrupt()
            return DONE

        first_turn = (
            ask("read") if operation == "model" else ask("read", "read", "read")
        )
        model = AsyncMock(
            side_effect=[first_turn, DONE] if operation == "tool" else None,
            return_value=first_turn,
        )

        async def model_turn(*args: object) -> ModelTurn:
            if operation == "model" and model.await_count == 1:
                return await interrupted_model(*args)
            return await model(*args)

        task = asyncio.create_task(
            explore(
                model_turn,
                registry_with(reader),
                ExplorationBudget(timeout_seconds=0.25 if stop == "timeout" else 5),
                cancel_event,
            )
        )
        await asyncio.wait_for(started.wait(), timeout=2)
        if stop == "cancelled":
            cancel_event.set()
        if stop == "task_cancelled":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            result = await task
            assert result.status == stop
            assert result.findings is None
            assert result.history.summary().tool_result_count == 1
            assert result.history.summary().pending_tool_call_count == (
                2 if operation == "tool" else 0
            )
            assert result.usage.tool_calls_started == (2 if operation == "tool" else 1)
            assert result.model_steps == (1 if operation == "tool" else 2)
        assert cleaned.is_set()
        assert model.await_count == 1
        assert executions == (2 if operation == "tool" else 1)

    asyncio.run(scenario())


def test_pre_cancelled_and_natural_completion() -> None:
    async def scenario() -> None:
        cancel_event = asyncio.Event()
        cancel_event.set()
        model = AsyncMock(return_value=DONE)
        registry = ToolRegistry(permissions=frozenset())
        budget = ExplorationBudget(max_tool_calls=0, timeout_seconds=5)

        stopped = await explore(model, registry, budget, cancel_event)
        assert stopped.status == "cancelled"
        model.assert_not_awaited()

        cancel_event.clear()
        completed = await explore(model, registry, budget, cancel_event)
        assert completed.status == "completed"
        assert completed.findings == ()
        model.assert_awaited_once()

    asyncio.run(scenario())


def test_model_timeout_error_keeps_its_existing_failure_semantics() -> None:
    model = AsyncMock(side_effect=TimeoutError("model adapter"))
    with pytest.raises(TimeoutError, match="model adapter"):
        asyncio.run(
            explore(
                model,
                ToolRegistry(permissions=frozenset()),
                ExplorationBudget(timeout_seconds=5),
            )
        )


def test_cancelling_snapshot_wait_stops_follow_up_git_commands(
    repository_path: Path,
) -> None:
    async def scenario() -> None:
        loop = asyncio.get_running_loop()
        started = asyncio.Event()
        resume = asyncio.Event()
        git_cancelled = False

        def query(repository: GitRepository) -> None:
            nonlocal git_cancelled
            loop.call_soon_threadsafe(started.set)
            asyncio.run_coroutine_threadsafe(resume.wait(), loop).result(timeout=2)
            try:
                repository.status()
            except GitCancelledError:
                git_cancelled = True
                raise

        task = asyncio.create_task(query_snapshot(repository_path, query))
        await asyncio.wait_for(started.wait(), timeout=2)
        task.cancel()
        await asyncio.sleep(0)
        resume.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert git_cancelled

    asyncio.run(scenario())


def test_model_and_tool_share_one_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    async def scenario() -> None:
        clock = asyncio.get_running_loop()
        original_time = clock.time
        elapsed = 0.0
        monkeypatch.setattr(clock, "time", lambda: original_time() + elapsed)
        requests = 0

        async def model(*_args: object) -> ModelTurn:
            nonlocal elapsed, requests
            requests += 1
            elapsed += 3
            return ask("read")

        async def reader(_arguments: ToolArguments) -> AsyncIterator[str]:
            nonlocal elapsed
            elapsed += 3
            yield "sample"

        result = await explore(
            model, registry_with(reader), ExplorationBudget(timeout_seconds=5)
        )
        assert result.status == "timeout"
        assert requests == result.model_steps == result.usage.tool_calls_started == 1
        assert result.history.summary().tool_result_count == 1

    asyncio.run(scenario())
