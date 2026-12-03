"""按运行权限调度显式注册的只读工具。"""

import asyncio
import math
import re
from collections.abc import AsyncGenerator, Callable
from contextlib import aclosing
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from reviewguard.observability.review import observe_call
from reviewguard.schemas.model import ToolCall, ToolDefinition
from reviewguard.schemas.tool import ToolArguments, ToolErrorCode, ToolResult


class ToolExecutionError(RuntimeError):
    """处理器可向模型公开的稳定错误。"""

    def __init__(self, code: ToolErrorCode) -> None:
        super().__init__(code)
        self.code = code


@dataclass(frozen=True)
class ReadOnlyTool[Arguments: ToolArguments]:
    """应用注册的工具。处理器异步产出文本并响应取消。

    输出上限以 UTF-8 字节计，截止时间涵盖输出读取与生成器关闭。
    处理器执行的 I/O 应支持取消或有自己的进程与网络超时。
    """

    name: str
    description: str
    permission: str
    arguments: type[Arguments]
    handler: Callable[[Arguments], AsyncGenerator[str, None]]
    max_output_bytes: int
    timeout_seconds: float

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", self.name):
            raise ValueError("工具名必须为 1 至 64 个字母、数字、下划线或连字符")
        if not self.description.strip() or not self.permission.strip():
            raise ValueError("工具说明和权限不能为空")
        if type(self.max_output_bytes) is not int or self.max_output_bytes < 1:
            raise ValueError("工具输出上限必须为正整数字节数")
        if not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise ValueError("工具超时必须为有限正数")


class ToolRegistry:
    """持有单次运行的权限及工具，按注册顺序公开授权定义。"""

    def __init__(self, *, permissions: frozenset[str]) -> None:
        self._permissions = frozenset(permissions)
        self._tools: dict[str, ReadOnlyTool[Any]] = {}

    def register(self, tool: ReadOnlyTool[Any]) -> None:
        """登记应用提供的处理器。重名时报错并保留原注册。"""
        if tool.name in self._tools:
            raise ValueError("工具名已注册")
        self._tools[tool.name] = tool

    def definitions(self) -> tuple[ToolDefinition, ...]:
        """为模型生成本次运行有权调用的工具定义。"""
        return tuple(
            ToolDefinition(
                tool.name, tool.description, tool.arguments.model_json_schema()
            )
            for tool in self._tools.values()
            if tool.permission in self._permissions
        )

    async def dispatch(self, call: ToolCall) -> ToolResult:
        """依次检查注册、运行权限与参数，再执行工具。

        工具超时和失败以错误码表示，外部取消向调用者传播。
        """
        with observe_call("tool") as observed:
            result = await self._dispatch(call)
            if observed is not None:
                observed.failed = result.error is not None
        return result

    async def _dispatch(self, call: ToolCall) -> ToolResult:
        tool = self._tools.get(call.name)
        if tool is None:
            return ToolResult(call.id, call.name, error=ToolErrorCode.UNKNOWN_TOOL)
        if tool.permission not in self._permissions:
            return ToolResult(call.id, call.name, error=ToolErrorCode.PERMISSION_DENIED)
        try:
            arguments = tool.arguments.model_validate(call.arguments, strict=True)
        except ValidationError:
            return ToolResult(call.id, call.name, error=ToolErrorCode.INVALID_ARGUMENTS)

        deadline = asyncio.timeout(tool.timeout_seconds)
        try:
            async with deadline:
                content, truncated = await _collect_output(
                    tool.handler(arguments), tool.max_output_bytes
                )
        except ToolExecutionError as error:
            return ToolResult(call.id, call.name, error=error.code)
        except Exception:  # noqa: BLE001 - 工具异常在模型边界归为稳定错误。
            error = (
                ToolErrorCode.TIMEOUT
                if deadline.expired()
                else ToolErrorCode.EXECUTION_FAILED
            )
            return ToolResult(call.id, call.name, error=error)
        if deadline.expired():
            return ToolResult(call.id, call.name, error=ToolErrorCode.TIMEOUT)
        return ToolResult(call.id, call.name, content=content, truncated=truncated)


async def _collect_output(
    chunks: AsyncGenerator[str, None], max_output_bytes: int
) -> tuple[str, bool]:
    output = bytearray()
    async with aclosing(chunks):
        async for chunk in chunks:
            # 纯内存工具也需要给截止时间和调用方取消留出检查点。
            await asyncio.sleep(0)
            data = chunk.encode("utf-8")
            remaining = max_output_bytes - len(output)
            output.extend(data[:remaining])
            if len(data) > remaining:
                return output.decode("utf-8", errors="ignore"), True
    return output.decode("utf-8"), False
