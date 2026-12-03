"""从调用方验证 Agent 消息历史、存储往返和摘要。"""

import asyncio
import json
from collections.abc import AsyncGenerator
from typing import Any

import pytest
from pydantic import ValidationError

from reviewguard.schemas.agent import (
    AgentAssistantMessage,
    AgentHistory,
    InstructionMessage,
    ToolResultMessage,
)
from reviewguard.schemas.model import AssistantMessage, ToolCall
from reviewguard.schemas.tool import ToolArguments, ToolErrorCode, ToolResult
from reviewguard.tools.registry import ReadOnlyTool, ToolRegistry


class ReadArguments(ToolArguments):
    path: str


def test_out_of_order_results_round_trip() -> None:
    async def read_file(arguments: ReadArguments) -> AsyncGenerator[str, None]:
        yield f"源码 {arguments.path}"

    registry = ToolRegistry(permissions=frozenset({"read"}))
    registry.register(
        ReadOnlyTool("read_file", "读取文件", "read", ReadArguments, read_file, 12, 1)
    )
    read = ToolCall("provider-id-read", "read_file", {"path": "private.py"})
    invalid = ToolCall("provider-id-invalid", "read_file", {"path": 1})
    messages = (
        InstructionMessage(role="system", content="系统提示"),
        InstructionMessage(role="user", content="用户提示"),
        AgentAssistantMessage(message=AssistantMessage("助手正文", (read, invalid))),
    )

    async def collect_results() -> tuple[ToolResult, ToolResult]:
        # 让第二条调用先回传，成功结果同时触发真实注册表的输出限额。
        return await registry.dispatch(invalid), await registry.dispatch(read)

    failed, succeeded = asyncio.run(collect_results())
    history = AgentHistory(
        schema_version="1.0",
        messages=(
            *messages,
            ToolResultMessage(result=failed),
            ToolResultMessage(result=succeeded),
            AgentAssistantMessage(message=AssistantMessage("审查完成")),
        ),
    )

    saved = history.model_dump_json()
    restored = AgentHistory.model_validate_json(saved)
    assert restored == history
    assert '"schema_version":"1.0"' in saved
    assert restored.messages[3:5] == (
        ToolResultMessage(
            result=ToolResult(
                invalid.id, invalid.name, error=ToolErrorCode.INVALID_ARGUMENTS
            )
        ),
        ToolResultMessage(
            result=ToolResult(read.id, read.name, content="源码 priva", truncated=True)
        ),
    )
    summary = restored.summary()
    assert summary.model_dump(mode="json") == {
        "message_count": 6,
        "tool_call_count": 2,
        "tool_result_count": 2,
        "pending_tool_call_count": 0,
        "truncated_tool_result_count": 1,
        "tool_error_counts": {"invalid_arguments": 1},
    }
    for private in ("提示", "助手正文", "审查完成", "private.py", "源码", read.id):
        assert private not in summary.model_dump_json()
        assert private not in repr(restored)


def test_partial_batch_can_resume_and_later_batch_can_reuse_id() -> None:
    call = ToolCall("call", "read_file", {})
    assistant = AgentAssistantMessage(message=AssistantMessage(None, (call,)))
    result = ToolResultMessage(result=ToolResult(call.id, call.name, content=""))
    history = AgentHistory(schema_version="1.0", messages=(assistant,))
    restored = AgentHistory.model_validate_json(history.model_dump_json())
    assert restored.summary().pending_tool_call_count == 1

    completed = AgentHistory(
        schema_version=restored.schema_version,
        messages=(*restored.messages, result, assistant, result),
    )
    assert completed.summary().pending_tool_call_count == 0
    assert completed.summary().tool_result_count == 2


@pytest.mark.parametrize(
    "scenario",
    ["duplicate_call", "unknown_id", "wrong_tool", "duplicate_result", "next_turn"],
)
def test_invalid_result_links_are_rejected(scenario: str) -> None:
    call = ToolCall("call", "read_file", {})
    calls = (call, call) if scenario == "duplicate_call" else (call,)
    assistant = AgentAssistantMessage(message=AssistantMessage(None, calls))
    result = ToolResultMessage(result=ToolResult(call.id, call.name, content=""))
    endings = {
        "duplicate_call": (),
        "unknown_id": (
            ToolResultMessage(result=ToolResult("other", call.name, content="")),
        ),
        "wrong_tool": (
            ToolResultMessage(result=ToolResult(call.id, "other", content="")),
        ),
        "duplicate_result": (result, result),
        "next_turn": (AgentAssistantMessage(message=AssistantMessage("审查完成")),),
    }
    with pytest.raises(ValidationError, match="本批|每批"):
        AgentHistory(schema_version="1.0", messages=(assistant, *endings[scenario]))


@pytest.mark.parametrize(
    "result",
    [
        ToolResult("call", "read_file"),
        ToolResult("call", "read_file", content="源码", error=ToolErrorCode.TIMEOUT),
        ToolResult("call", "read_file", error=ToolErrorCode.TIMEOUT, truncated=True),
    ],
)
def test_tool_result_requires_success_text_or_error_code(result: ToolResult) -> None:
    with pytest.raises(ValidationError, match="结果"):
        ToolResultMessage(result=result)


@pytest.mark.parametrize(
    "state",
    [
        {},
        {"schema_version": "2.0"},
        {"schema_version": "1.0", "messages": [{"role": "unsupported"}]},
    ],
)
def test_unversioned_or_unknown_workflow_state_is_rejected(
    state: dict[str, Any],
) -> None:
    with pytest.raises(ValidationError):
        AgentHistory.model_validate_json(json.dumps(state))


def test_persisted_failure_accepts_only_a_stable_error_code() -> None:
    call = ToolCall("call", "read_file", {})
    history = AgentHistory(
        schema_version="1.0",
        messages=(
            AgentAssistantMessage(message=AssistantMessage(None, (call,))),
            ToolResultMessage(
                result=ToolResult(call.id, call.name, error=ToolErrorCode.TIMEOUT)
            ),
        ),
    )
    state = history.model_dump_json().replace('"timeout"', '"私有异常内容"')
    with pytest.raises(ValidationError):
        AgentHistory.model_validate_json(state)
