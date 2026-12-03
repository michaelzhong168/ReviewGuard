"""在当前运行的只读工具权限内执行有界审查。"""

import asyncio
import json
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, field
from typing import Literal, Protocol

from reviewguard.review.exploration_budget import ExplorationBudget, ExplorationUsage
from reviewguard.review.output import parse_findings
from reviewguard.schemas.agent import (
    AgentAssistantMessage,
    AgentHistory,
    AgentMessage,
    InstructionMessage,
    ToolResultMessage,
)
from reviewguard.schemas.model import ModelTurn, ToolCall, ToolDefinition
from reviewguard.schemas.review import Finding
from reviewguard.schemas.tool import ToolResult

_DEFAULT_BUDGET = ExplorationBudget()

AgentModel = Callable[[AgentHistory, tuple[ToolDefinition, ...]], Awaitable[ModelTurn]]


class AgentTools(Protocol):
    """只读 Agent 循环使用的工具清单和调度接口。"""

    def definitions(self) -> tuple[ToolDefinition, ...]: ...
    async def dispatch(self, call: ToolCall) -> ToolResult: ...


StopReason = Literal[
    "completed",
    "step_limit",
    "tool_call_limit",
    "context_limit",
    "timeout",
    "cancelled",
]


@dataclass(frozen=True)
class AgentLoopResult:
    """保留运行历史和用量，发现为 None 表示模型尚未完成审查。"""

    status: StopReason
    model_steps: int
    history: AgentHistory = field(repr=False)
    findings: tuple[Finding, ...] | None = field(repr=False)
    usage: ExplorationUsage = field(default_factory=lambda: ExplorationUsage(0, 0))


async def run_agent_loop(
    *,
    system_prompt: str,
    prompt: str,
    model: AgentModel,
    registry: AgentTools,
    max_steps: int,
    budget: ExplorationBudget = _DEFAULT_BUDGET,
    cancel_event: asyncio.Event | None = None,
) -> AgentLoopResult:
    """模型和工具共用运行截止时间，工具按收到的顺序调度。

    上下文按工具定义和各消息的紧凑 JSON 字节数累计，每条只计一次。
    超限时保留已返回的消息和结果。模型步数和工具调用数按启动计，
    包括运行中被中断的调用。cancel_event 请求返回部分结果。
    任务取消、模型请求异常和无效审查输出继续向上传播。
    """
    if type(max_steps) is not int or max_steps < 1:
        raise ValueError("模型步数上限必须为正整数")

    loop = asyncio.get_running_loop()
    expires_at = (
        loop.time() + budget.timeout_seconds
        if budget.timeout_seconds is not None
        else None
    )
    deadline = asyncio.timeout_at(expires_at)
    messages: list[AgentMessage] = []
    model_steps = 0
    tool_calls = 0
    context_bytes = 0
    cancel_interrupt = False

    def append(message: AgentMessage) -> None:
        nonlocal context_bytes
        messages.append(message)
        context_bytes += exploration_json_bytes(message.model_dump(mode="json"))

    def history() -> AgentHistory:
        return AgentHistory(schema_version="1.0", messages=tuple(messages))

    def result(
        status: StopReason, findings: tuple[Finding, ...] | None = None
    ) -> AgentLoopResult:
        return AgentLoopResult(
            status,
            model_steps,
            history(),
            findings,
            ExplorationUsage(tool_calls, context_bytes),
        )

    def stop_reason() -> StopReason | None:
        if cancel_interrupt:
            return "cancelled"
        if expires_at is not None and loop.time() >= expires_at:
            return "timeout"
        if cancel_event is not None and cancel_event.is_set():
            return "cancelled"
        if (
            budget.max_context_bytes is not None
            and context_bytes > budget.max_context_bytes
        ):
            return "context_limit"
        return None

    async def interrupt_on_cancel(event: asyncio.Event) -> None:
        nonlocal cancel_interrupt
        await event.wait()
        if expires_at is None or loop.time() < expires_at:
            cancel_interrupt = True
            deadline.reschedule(loop.time())

    watcher = None
    try:
        async with deadline:
            if cancel_event is not None:
                watcher = asyncio.create_task(interrupt_on_cancel(cancel_event))
            append(InstructionMessage(role="system", content=system_prompt))
            append(InstructionMessage(role="user", content=prompt))
            definitions = registry.definitions()
            context_bytes += sum(
                exploration_json_bytes(asdict(tool)) for tool in definitions
            )

            while model_steps < max_steps:
                await asyncio.sleep(0)
                request_history = history()
                if reason := stop_reason():
                    return result(reason)
                model_steps += 1
                turn = await model(request_history, definitions)
                append(AgentAssistantMessage(message=turn.message))
                if reason := stop_reason():
                    return result(reason)
                if turn.finish_reason == "stop":
                    findings = tuple(parse_findings(turn.message.content or ""))
                    if reason := stop_reason():
                        return result(reason)
                    return result("completed", findings)
                if model_steps == max_steps:
                    return result("step_limit")

                # 在调度前校验整批调用的标识和工具名。
                history()
                for call in turn.message.tool_calls:
                    await asyncio.sleep(0)
                    if reason := stop_reason():
                        return result(reason)
                    if (
                        budget.max_tool_calls is not None
                        and tool_calls >= budget.max_tool_calls
                    ):
                        return result("tool_call_limit")
                    tool_calls += 1
                    tool_result = await registry.dispatch(call)
                    append(ToolResultMessage(result=tool_result))
            raise AssertionError("正数步数上限必须产生终止结果")
    except TimeoutError:
        if not deadline.expired():
            raise
        return result("cancelled" if cancel_interrupt else "timeout")
    finally:
        if watcher is not None:
            watcher.cancel()
            await asyncio.gather(watcher, return_exceptions=True)


def exploration_json_bytes(value: object) -> int:
    """按探索协议使用紧凑 JSON 的 UTF-8 字节数计费。"""
    return len(json.dumps(value, separators=(",", ":")).encode("utf-8"))
