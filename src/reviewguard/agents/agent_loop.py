"""在当前运行的只读工具权限内执行有界审查。"""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Literal

from reviewguard.review.output import parse_findings
from reviewguard.schemas.agent import (
    AgentAssistantMessage,
    AgentHistory,
    AgentMessage,
    InstructionMessage,
    ToolResultMessage,
)
from reviewguard.schemas.model import ModelTurn, ToolDefinition
from reviewguard.schemas.review import Finding
from reviewguard.tools.registry import ToolRegistry

AgentModel = Callable[[AgentHistory, tuple[ToolDefinition, ...]], Awaitable[ModelTurn]]


@dataclass(frozen=True)
class AgentLoopResult:
    """保留运行历史，发现为 None 表示模型尚未完成审查。"""

    status: Literal["completed", "step_limit"]
    model_steps: int
    history: AgentHistory = field(repr=False)
    findings: tuple[Finding, ...] | None = field(repr=False)


async def run_agent_loop(
    *,
    system_prompt: str,
    prompt: str,
    model: AgentModel,
    registry: ToolRegistry,
    max_steps: int,
) -> AgentLoopResult:
    """每步请求模型一次。工具按模型返回顺序调度。

    最后一步仍请求工具时，保留待处理调用并返回 step_limit。
    模型请求异常、无效审查输出和调用方取消向上传播。
    """
    if type(max_steps) is not int or max_steps < 1:
        raise ValueError("模型步数上限必须为正整数")

    messages: list[AgentMessage] = [
        InstructionMessage(role="system", content=system_prompt),
        InstructionMessage(role="user", content=prompt),
    ]
    history = AgentHistory(schema_version="1.0", messages=tuple(messages))
    definitions = registry.definitions()
    for step in range(1, max_steps + 1):
        turn = await model(history, definitions)
        messages.append(AgentAssistantMessage(message=turn.message))
        history = AgentHistory(schema_version="1.0", messages=tuple(messages))
        if turn.finish_reason == "stop":
            findings = tuple(parse_findings(turn.message.content or ""))
            return AgentLoopResult("completed", step, history, findings)
        if step == max_steps:
            return AgentLoopResult("step_limit", step, history, None)

        for call in turn.message.tool_calls:
            result = await registry.dispatch(call)
            messages.append(ToolResultMessage(result=result))
        history = AgentHistory(schema_version="1.0", messages=tuple(messages))

    raise AssertionError("正数步数上限必须产生终止结果")
