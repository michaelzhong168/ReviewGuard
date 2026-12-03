"""Agent 的版本化消息历史及可写入日志的运行摘要。"""

from collections import Counter
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from reviewguard.schemas.model import AssistantMessage
from reviewguard.schemas.tool import ToolErrorCode, ToolResult


class _HistoryModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
        hide_input_in_errors=True,
        revalidate_instances="always",
        allow_inf_nan=False,
    )


class InstructionMessage(_HistoryModel):
    """系统指令或用户输入。"""

    role: Literal["system", "user"]
    content: str = Field(repr=False)


class AgentAssistantMessage(_HistoryModel):
    """助手回复，携带原有模型消息及本批调用。"""

    role: Literal["assistant"] = "assistant"
    message: AssistantMessage = Field(repr=False)


class ToolResultMessage(_HistoryModel):
    """工具回复，可带成功文本或公开的失败码。"""

    role: Literal["tool"] = "tool"
    result: ToolResult = Field(repr=False)

    @model_validator(mode="after")
    def _validate_result(self) -> Self:
        result = self.result
        if result.error is None:
            if result.content is None:
                raise ValueError("成功结果必须提供文本")
        elif result.content is not None or result.truncated:
            raise ValueError("失败结果只能提供错误码")
        return self


AgentMessage = Annotated[
    InstructionMessage | AgentAssistantMessage | ToolResultMessage,
    Field(discriminator="role"),
]


class AgentHistorySummary(BaseModel):
    """允许记录的计数及稳定错误分类。"""

    message_count: int
    tool_call_count: int
    tool_result_count: int
    pending_tool_call_count: int
    truncated_tool_result_count: int
    tool_error_counts: dict[ToolErrorCode, int]


class AgentHistory(_HistoryModel):
    """按收到的顺序保存消息。末尾允许有一批尚未回传的工具调用。"""

    schema_version: Literal["1.0"]
    messages: tuple[AgentMessage, ...] = Field(default=(), repr=False)

    @model_validator(mode="after")
    def _validate_result_links(self) -> Self:
        pending: dict[str, str] = {}
        for entry in self.messages:
            if isinstance(entry, ToolResultMessage):
                result = entry.result
                if pending.pop(result.call_id, None) != result.name:
                    raise ValueError("工具结果须对应本批尚未回传的调用 ID 和工具名")
                continue

            if pending:
                raise ValueError("本批工具调用须全部回传后才能添加下一条非工具消息")
            if isinstance(entry, AgentAssistantMessage):
                for call in entry.message.tool_calls:
                    if (
                        not call.id.strip()
                        or not call.name.strip()
                        or call.id in pending
                    ):
                        raise ValueError(
                            "每批调用必须包含非空工具名和唯一的非空调用 ID"
                        )
                    pending[call.id] = call.name
        return self

    def summary(self) -> AgentHistorySummary:
        """提取可记录的元数据。完整消息历史含运行内容，供工作流状态使用。"""
        calls = 0
        results = 0
        truncated = 0
        errors: Counter[ToolErrorCode] = Counter()
        for entry in self.messages:
            if isinstance(entry, AgentAssistantMessage):
                calls += len(entry.message.tool_calls)
            elif isinstance(entry, ToolResultMessage):
                results += 1
                truncated += entry.result.truncated
                if entry.result.error is not None:
                    errors[entry.result.error] += 1
        return AgentHistorySummary(
            message_count=len(self.messages),
            tool_call_count=calls,
            tool_result_count=results,
            pending_tool_call_count=calls - results,
            truncated_tool_result_count=truncated,
            tool_error_counts=dict(errors),
        )
