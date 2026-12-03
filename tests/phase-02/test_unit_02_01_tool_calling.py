"""以真实 SDK 和受控 HTTP 传输验收单轮 Tool Calling。"""

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock

import httpx
import pytest
from openai import DefaultAsyncHttpxClient

from reviewguard.config.settings import load_config
from reviewguard.models.bailian import (
    LLMRequestError,
    LLMResponseError,
    LLMResponseTooLargeError,
    LLMToolUnsupportedError,
    generate_with_tools,
)
from reviewguard.schemas.model import (
    AssistantMessage,
    ModelTurn,
    TokenUsage,
    ToolCall,
    ToolDefinition,
)

KEY = "test-secret"
BASE_URL = "https://test.example.invalid/compatible-mode/v1"
TOOL = ToolDefinition("lookup_note", "查询说明", {"type": "object"})
USAGE = TokenUsage(5, 2, 7)


@pytest.fixture
def async_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[AsyncMock, list[httpx.AsyncClient]]:
    handle = AsyncMock()
    clients = []

    def build_client(**kwargs: object) -> httpx.AsyncClient:
        client = DefaultAsyncHttpxClient(
            transport=httpx.MockTransport(handle), **kwargs
        )
        clients.append(client)
        return client

    monkeypatch.setattr(
        "reviewguard.models.bailian.DefaultAsyncHttpxClient", build_client
    )
    return handle, clients


async def generate(*, enabled: bool = True) -> ModelTurn:
    config = load_config(overrides={"DASHSCOPE_API_KEY": KEY, "LLM_BASE_URL": BASE_URL})
    return await generate_with_tools(
        config,
        model="qwen-test",
        prompt="查询合成说明",
        system_prompt="根据现有信息回答",
        tools=(TOOL,) if enabled else (),
    )


def reply(
    reason: str, content: str | None, calls: list | None = None
) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [
                {
                    "finish_reason": reason,
                    "message": {
                        "role": "assistant",
                        "content": content,
                        "tool_calls": calls,
                    },
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
        },
    )


def call(call_id: str, arguments: str, name: str = TOOL.name) -> dict:
    return {
        "type": "function",
        "id": call_id,
        "function": {"name": name, "arguments": arguments},
    }


@pytest.mark.parametrize("enabled", [True, False])
def test_direct_reply(
    async_transport: tuple[AsyncMock, list[httpx.AsyncClient]],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    enabled: bool,
) -> None:
    # 分别启用和禁用工具，核对直接回答的结果、请求字段以及日志脱敏。
    handle, clients = async_transport
    handle.return_value = reply("stop", "已回答")
    monkeypatch.setenv("OPENAI_ORG_ID", "unrelated-org")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "unrelated-project")
    with caplog.at_level(logging.DEBUG):
        assert asyncio.run(generate(enabled=enabled)) == ModelTurn(
            AssistantMessage("已回答"), "stop", USAGE
        )

    request = handle.call_args.args[0]
    assert str(request.url) == f"{BASE_URL}/chat/completions"
    expected = {
        "model": "qwen-test",
        "messages": [
            {"role": "system", "content": "根据现有信息回答"},
            {"role": "user", "content": "查询合成说明"},
        ],
        "stream": False,
    }
    if enabled:
        expected["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": TOOL.name,
                    "description": TOOL.description,
                    "parameters": TOOL.parameters,
                },
            }
        ]
    assert json.loads(request.content) == expected
    assert request.headers["Authorization"] == f"Bearer {KEY}"
    assert "OpenAI-Organization" not in request.headers
    assert "OpenAI-Project" not in request.headers
    assert KEY not in caplog.text
    assert "查询合成说明" not in caplog.text
    assert clients[0].is_closed


@pytest.mark.parametrize("ids", [("call-b",), ("call-b", "call-a")])
def test_retains_call_ids_order_and_arguments(
    async_transport: tuple[AsyncMock, list[httpx.AsyncClient]],
    ids: tuple[str, ...],
) -> None:
    # 分别返回一条和两条工具调用，核对标识、顺序和解码后的参数。
    handle, _ = async_transport
    handle.return_value = reply(
        "tool_calls", "查询中", [call(call_id, '{"note": 1}') for call_id in ids]
    )
    assert asyncio.run(generate()) == ModelTurn(
        AssistantMessage(
            "查询中",
            tuple(ToolCall(call_id, TOOL.name, {"note": 1}) for call_id in ids),
        ),
        "tool_calls",
        USAGE,
    )


@pytest.mark.parametrize(
    ("calls", "diagnostic"),
    [
        ([], "缺少工具调用"),
        ([call("", "{}")], "缺少有效 ID"),
        ([call("id", "{sensitive")], "无效的 JSON"),
        ([call("id", '{"x":NaN}')], "无效的 JSON"),
        ([call("id", "[]")], "解码为 JSON 对象"),
        ([call("id", "{}", name="private-tool")], "未声明的工具"),
        ([call("id", "{}"), call("id", "{}")], "ID 重复"),
    ],
)
def test_invalid_calls(
    async_transport: tuple[AsyncMock, list[httpx.AsyncClient]],
    calls: list,
    diagnostic: str,
) -> None:
    # 用参数化响应覆盖非法的工具调用结构，确认适配器报告响应错误。
    handle, _ = async_transport
    handle.return_value = reply("tool_calls", None, calls)
    with pytest.raises(LLMResponseError, match=diagnostic) as error:
        asyncio.run(generate())
    assert error.value.usage == USAGE
    assert "sensitive" not in str(error.value)
    assert "private-tool" not in str(error.value)


@pytest.mark.parametrize(("reason", "enabled"), [("stop", True), ("tool_calls", False)])
def test_rejects_unexpected_tool_calls(
    async_transport: tuple[AsyncMock, list[httpx.AsyncClient]],
    reason: str,
    enabled: bool,
) -> None:
    # 关闭工具后让模型仍返回工具调用，确认适配器拒绝意外调用。
    handle, _ = async_transport
    handle.return_value = reply(reason, "回答", [call("id", "{}")])
    with pytest.raises(LLMResponseError, match="工具"):
        asyncio.run(generate(enabled=enabled))


@pytest.mark.parametrize("status", [200, 400])
def test_rejected_tool_capability_is_redacted(
    async_transport: tuple[AsyncMock, list[httpx.AsyncClient]], status: int
) -> None:
    # 模拟供应商拒绝工具能力，核对异常映射和敏感内容脱敏。
    handle, clients = async_transport
    handle.return_value = httpx.Response(
        status, json={"error": {"message": f"{KEY} does not support tools"}}
    )
    with pytest.raises(LLMToolUnsupportedError, match="不支持") as error:
        asyncio.run(generate())
    assert KEY not in str(error.value)
    handle.assert_awaited_once()
    assert clients[0].is_closed


def test_unspecified_http_failure_reports_status(
    async_transport: tuple[AsyncMock, list[httpx.AsyncClient]],
) -> None:
    # 模拟普通供应商 HTTP 错误，确认可从诊断中识别状态码。
    handle, _ = async_transport
    handle.return_value = httpx.Response(400, json={"error": {"message": KEY}})
    with pytest.raises(LLMRequestError, match="拒绝工具调用请求.*400") as error:
        asyncio.run(generate())
    assert type(error.value) is LLMRequestError
    assert KEY not in str(error.value)


class ResponseStream(httpx.AsyncByteStream):
    def __init__(self) -> None:
        self.reading = asyncio.Event()
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield b"{"
        self.reading.set()
        await asyncio.Event().wait()

    async def aclose(self) -> None:
        self.closed = True


def test_cancellation_closes_response_and_client(
    async_transport: tuple[AsyncMock, list[httpx.AsyncClient]],
) -> None:
    # 取消正在读取响应的任务，核对响应流和客户端都已关闭。
    handle, clients = async_transport

    async def cancel_in_body() -> None:
        stream = ResponseStream()
        handle.return_value = httpx.Response(200, stream=stream)
        async with asyncio.timeout(2):
            task = asyncio.create_task(generate())
            await stream.reading.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert stream.closed
        assert clients[0].is_closed

    asyncio.run(cancel_in_body())


def test_async_response_size_limit(
    async_transport: tuple[AsyncMock, list[httpx.AsyncClient]],
) -> None:
    # 让异步响应超过上限，确认适配器及早终止并关闭连接。
    handle, clients = async_transport

    class OversizedStream(ResponseStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b"a" * (1024 * 1024)
            yield b"b"

    stream = OversizedStream()
    handle.return_value = httpx.Response(200, stream=stream)
    with pytest.raises(LLMResponseTooLargeError):
        asyncio.run(generate())
    assert stream.closed
    assert clients[0].is_closed
