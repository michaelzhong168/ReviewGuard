"""单轮模型交互使用的供应商无关契约。"""

from dataclasses import dataclass
from typing import Literal

from pydantic import JsonValue


@dataclass(frozen=True)
class TokenUsage:
    """服务报告的输入、输出和总 Token 数。"""

    input_tokens: int
    output_tokens: int
    total_tokens: int


@dataclass(frozen=True)
class ToolDefinition:
    """提供给模型的工具名称、说明和参数 JSON Schema 对象。"""

    name: str
    description: str
    parameters: dict[str, JsonValue]


@dataclass(frozen=True)
class ToolCall:
    """模型请求调用的工具、关联标识与已解码的参数对象。"""

    id: str
    name: str
    arguments: dict[str, JsonValue]


@dataclass(frozen=True)
class AssistantMessage:
    """助手文本和按模型响应顺序排列的调用请求。"""

    content: str | None
    tool_calls: tuple[ToolCall, ...] = ()


@dataclass(frozen=True)
class ModelTurn:
    """成功完成的单轮消息、完成原因及可选 Token 用量。"""

    message: AssistantMessage
    finish_reason: Literal["stop", "tool_calls"]
    usage: TokenUsage | None
