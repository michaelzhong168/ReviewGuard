"""发起单次阿里云百炼请求并读取生成内容与模型用量。"""

import json
import logging
import re
from collections.abc import AsyncIterator, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from httpx import (
    URL,
    AsyncBaseTransport,
    AsyncByteStream,
    BaseTransport,
    InvalidURL,
    Response,
    SyncByteStream,
)
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    DefaultAsyncHttpxClient,
    DefaultHttpxClient,
    OpenAI,
    omit,
)
from openai.types.chat import (
    ChatCompletionAssistantMessageParam,
    ChatCompletionFunctionToolParam,
    ChatCompletionMessageParam,
)

from reviewguard.config.settings import ConfigError, ReviewConfig
from reviewguard.observability.review import observe_call
from reviewguard.schemas.agent import (
    AgentAssistantMessage,
    AgentHistory,
    InstructionMessage,
)
from reviewguard.schemas.model import (
    AssistantMessage,
    ModelTurn,
    TokenUsage,
    ToolCall,
    ToolDefinition,
)


class _BailianClient(OpenAI):
    @property
    def default_headers(self) -> dict[str, str]:
        # 由 SDK 根据显式凭据生成认证头。百炼请求不继承 OpenAI 环境请求头。
        return self.auth_headers


class _AsyncBailianClient(AsyncOpenAI):
    @property
    def default_headers(self) -> dict[str, str]:
        return self.auth_headers


_model_request_active = ContextVar("reviewguard_model_request_active", default=False)
_MAX_RESPONSE_BYTES = 1024 * 1024
_CONTENT_BLOCK_CODES = (
    "DataInspectionFailed",
    "data_inspection_failed",
    "Contain.Forbidden.Label.Error",
)


def _filter_sdk_log(record: logging.LogRecord) -> bool:
    return not (_model_request_active.get() and record.levelno <= logging.DEBUG)


class LLMRequestError(RuntimeError):
    """网络请求失败，或服务报告生成失败。"""


class LLMRateLimitError(LLMRequestError):
    """服务明确拒绝请求并返回 HTTP 429。"""


class LLMTimeoutError(LLMRequestError):
    """请求发送或读取时超过套接字超时。"""


class LLMToolUnsupportedError(LLMRequestError):
    """服务明确拒绝模型的工具调用能力。"""


class LLMResponseError(RuntimeError):
    """响应不可用，保留服务返回的有效 Token 用量。"""

    def __init__(self, message: str, *, usage: TokenUsage | None = None) -> None:
        super().__init__(message)
        self.usage = usage


class LLMResponseTooLargeError(LLMResponseError):
    """模型响应超过客户端允许的字节数。"""


class _BoundedResponseStream(SyncByteStream):
    def __init__(self, stream: SyncByteStream) -> None:
        self._stream = stream

    def __iter__(self) -> Iterator[bytes]:
        remaining = _MAX_RESPONSE_BYTES
        for chunk in self._stream:
            remaining -= len(chunk)
            if remaining < 0:
                raise LLMResponseTooLargeError("模型响应超过字节上限")
            yield chunk

    def close(self) -> None:
        self._stream.close()


class _AsyncBoundedResponseStream(AsyncByteStream):
    def __init__(self, stream: AsyncByteStream) -> None:
        self._stream = stream

    async def __aiter__(self) -> AsyncIterator[bytes]:
        remaining = _MAX_RESPONSE_BYTES
        async for chunk in self._stream:
            remaining -= len(chunk)
            if remaining < 0:
                raise LLMResponseTooLargeError("模型响应超过字节上限")
            yield chunk

    async def aclose(self) -> None:
        await self._stream.aclose()


def _bound_response(response: Response) -> None:
    if (
        response.headers.get("content-encoding", "identity").strip().lower()
        != "identity"
    ):
        raise LLMResponseError("模型响应使用了不支持的压缩编码")
    if response.is_stream_consumed:
        if len(response.content) > _MAX_RESPONSE_BYTES:
            raise LLMResponseTooLargeError("模型响应超过字节上限")
    elif isinstance(response.stream, SyncByteStream):
        response.stream = _BoundedResponseStream(response.stream)
    else:
        assert isinstance(response.stream, AsyncByteStream)
        response.stream = _AsyncBoundedResponseStream(response.stream)


async def _bound_async_response(response: Response) -> None:
    try:
        _bound_response(response)
    except LLMResponseError:
        await response.aclose()
        raise


class LLMTruncatedError(LLMResponseError):
    """模型达到输出限额，响应内容不完整。"""


class LLMRefusalError(LLMResponseError):
    """模型拒绝回答，或百炼拦截了请求或回复。"""


@dataclass(frozen=True)
class LLMResult:
    """模型生成的文本及可选用量。"""

    text: str
    usage: TokenUsage | None


_transport: ContextVar[BaseTransport | AsyncBaseTransport | None] = ContextVar(
    "bailian_transport", default=None
)


@contextmanager
def use_bailian_transport(
    transport: BaseTransport | AsyncBaseTransport,
) -> Iterator[None]:
    """将当前上下文的百炼请求交给调用方提供的 HTTP 传输。"""
    token = _transport.set(transport)
    try:
        yield
    finally:
        _transport.reset(token)


def generate_text(config: ReviewConfig, *, model: str, prompt: str) -> LLMResult:
    """通过配置中的百炼基础地址同步生成文本。"""
    return _generate(config, model=model, prompt=prompt)


def generate_json(
    config: ReviewConfig,
    *,
    model: str,
    prompt: str,
    max_output_tokens: int,
    system_prompt: str | None = None,
) -> LLMResult:
    """用支持 JSON Object 与输出限额的百炼模型发起一次请求。

    提示必须包含 JSON 指令。固定策略可通过 system_prompt 单独传入。
    限额包含思考与回答 Token。调用方校验
    返回文本的业务字段。适配器遇到失败时直接抛出异常。
    """
    if type(max_output_tokens) is not int or max_output_tokens <= 0:
        raise ValueError("模型输出 Token 限额必须为正整数")
    return _generate(
        config,
        model=model,
        prompt=prompt,
        max_output_tokens=max_output_tokens,
        system_prompt=system_prompt,
    )


def _generate(
    config: ReviewConfig,
    *,
    model: str,
    prompt: str,
    max_output_tokens: int | None = None,
    system_prompt: str | None = None,
) -> LLMResult:
    base_url = _base_url(config)
    messages = _prompt_messages(prompt, system_prompt)

    with (
        observe_call("model"),
        _map_request_errors(),
        _BailianClient(
            api_key=config.api_key.get_secret_value(),
            base_url=base_url,
            timeout=config.timeout_seconds,
            max_retries=0,
            http_client=DefaultHttpxClient(
                **(
                    {"transport": transport}
                    if (transport := _transport.get()) is not None
                    else {}
                ),
                follow_redirects=False,
                trust_env=False,
                headers={"Accept-Encoding": "identity"},
                event_hooks={"response": [_bound_response]},
            ),
        ) as client,
    ):
        response = client.chat.completions.with_raw_response.create(
            model=model,
            messages=messages,
            stream=False,
            response_format={"type": "json_object"}
            if max_output_tokens is not None
            else omit,
            max_completion_tokens=max_output_tokens
            if max_output_tokens is not None
            else omit,
        )

    payload = _read_payload(response.http_response)
    usage = _read_usage(payload.get("usage"))
    return LLMResult(_read_text(payload.get("choices"), usage), usage)


async def generate_with_tools(
    config: ReviewConfig,
    *,
    model: str,
    prompt: str,
    tools: Sequence[ToolDefinition] = (),
    system_prompt: str | None = None,
) -> ModelTurn:
    """发起一次非流式请求。工具为空时省略工具字段。

    保留助手文本、完成原因、调用顺序、调用 ID 和可选用量。
    工具参数解码为 JSON 对象，调用方负责按工具 Schema 校验和执行。
    服务失败或响应无效时抛出相应模型异常。取消向上传播并关闭客户端。
    """
    return await _generate_tool_turn(
        config,
        model=model,
        messages=_prompt_messages(prompt, system_prompt),
        tools=tools,
    )


async def generate_agent_turn(
    history: AgentHistory,
    tools: tuple[ToolDefinition, ...],
    *,
    config: ReviewConfig,
    model: str,
    max_output_tokens: int | None = None,
) -> ModelTurn:
    """发送完整的 Agent 历史。每批工具请求须已全部回传。"""
    if history.summary().pending_tool_call_count:
        raise ValueError("模型请求前须回传本批全部工具结果")
    return await _generate_tool_turn(
        config,
        model=model,
        messages=_agent_messages(history),
        tools=tools,
        max_output_tokens=max_output_tokens,
    )


def _agent_messages(history: AgentHistory) -> list[ChatCompletionMessageParam]:
    messages: list[ChatCompletionMessageParam] = []
    for entry in history.messages:
        if isinstance(entry, InstructionMessage):
            if entry.role == "system":
                messages.append({"role": "system", "content": entry.content})
            else:
                messages.append({"role": "user", "content": entry.content})
        elif isinstance(entry, AgentAssistantMessage):
            message = entry.message
            assistant: ChatCompletionAssistantMessageParam = {
                "role": "assistant",
                "content": message.content,
            }
            if message.tool_calls:
                assistant["tool_calls"] = [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {
                            "name": call.name,
                            "arguments": json.dumps(call.arguments, ensure_ascii=False),
                        },
                    }
                    for call in message.tool_calls
                ]
            messages.append(assistant)
        else:
            result = entry.result
            payload = (
                {"error": result.error}
                if result.error is not None
                else {"content": result.content, "truncated": result.truncated}
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": result.call_id,
                    "content": json.dumps(payload, ensure_ascii=False),
                }
            )
    return messages


async def _generate_tool_turn(
    config: ReviewConfig,
    *,
    model: str,
    messages: list[ChatCompletionMessageParam],
    tools: Sequence[ToolDefinition],
    max_output_tokens: int | None = None,
) -> ModelTurn:
    base_url = _base_url(config)
    definitions: list[ChatCompletionFunctionToolParam] = []
    tool_names: set[str] = set()
    for tool in tools:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", tool.name):
            raise ValueError("工具名称必须由 1 至 64 个字母、数字、下划线或连字符组成")
        if tool.name in tool_names:
            raise ValueError("工具定义名称重复")
        tool_names.add(tool.name)
        definitions.append(
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            }
        )

    with observe_call("model"), _map_request_errors(tools_enabled=bool(definitions)):
        async with _AsyncBailianClient(
            api_key=config.api_key.get_secret_value(),
            base_url=base_url,
            timeout=config.timeout_seconds,
            max_retries=0,
            http_client=DefaultAsyncHttpxClient(
                **(
                    {"transport": transport}
                    if (transport := _transport.get()) is not None
                    else {}
                ),
                follow_redirects=False,
                trust_env=False,
                headers={"Accept-Encoding": "identity"},
                event_hooks={"response": [_bound_async_response]},
            ),
        ) as client:
            response = await client.chat.completions.with_raw_response.create(
                model=model,
                messages=messages,
                stream=False,
                tools=definitions or omit,
                max_tokens=max_output_tokens if max_output_tokens is not None else omit,
            )

    payload = _read_payload(response.http_response, tools_enabled=bool(definitions))
    usage = _read_usage(payload.get("usage"))
    reason, message = _read_message(payload.get("choices"), usage, allow_tools=True)
    calls = message.get("tool_calls")
    if reason == "stop":
        if calls is not None and calls != []:
            raise LLMResponseError("模型工具请求与完成原因不一致", usage=usage)
        return ModelTurn(AssistantMessage(_require_text(message, usage)), "stop", usage)

    content = message.get("content")
    if content is not None and not isinstance(content, str):
        raise LLMResponseError("模型助手文本字段无效", usage=usage)
    requests = _read_tool_calls(calls, tool_names, usage)
    return ModelTurn(AssistantMessage(content, requests), "tool_calls", usage)


def _base_url(config: ReviewConfig) -> URL:
    if config.base_url is None:
        raise ConfigError("模型调用需要配置 LLM_BASE_URL")

    try:
        base_url = URL(config.base_url)
    except InvalidURL:
        raise ConfigError("LLM_BASE_URL 地址无效") from None

    if base_url.userinfo or base_url.query or base_url.fragment:
        raise ConfigError("LLM_BASE_URL 地址不得包含凭据、查询参数或片段")
    return base_url


def _prompt_messages(
    prompt: str, system_prompt: str | None
) -> list[ChatCompletionMessageParam]:
    messages: list[ChatCompletionMessageParam] = []
    if system_prompt is not None:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    return messages


@contextmanager
def _map_request_errors(*, tools_enabled: bool = False) -> Iterator[None]:
    # SDK 的 DEBUG 记录可能包含请求内容。仅抑制当前审查调用的记录。
    logging.getLogger("openai._base_client").addFilter(_filter_sdk_log)
    log_scope = _model_request_active.set(True)
    try:
        yield
    except APITimeoutError:
        raise LLMTimeoutError("模型请求超时") from None
    except APIStatusError as error:
        if error.status_code == 429:
            raise LLMRateLimitError("模型服务返回 HTTP 429") from None
        if error.status_code == 400 and error.code in _CONTENT_BLOCK_CODES:
            raise LLMRefusalError("模型服务拦截了请求或回复") from None
        if tools_enabled and error.status_code in (400, 404, 422):
            if _tools_unsupported(error.body):
                raise LLMToolUnsupportedError(
                    "模型服务不支持此请求的工具调用"
                ) from None
            raise LLMRequestError(
                f"模型服务拒绝工具调用请求（HTTP {error.status_code}）"
            ) from None
        raise LLMRequestError(f"模型服务返回 HTTP {error.status_code}") from None
    except APIConnectionError as error:
        if isinstance(error.__cause__, LLMResponseError):
            raise error.__cause__ from None
        raise LLMRequestError("模型网络请求失败") from None
    finally:
        _model_request_active.reset(log_scope)


def _tools_unsupported(error: object) -> bool:
    if not isinstance(error, dict):
        return False
    if error.get("code") in ("unsupported_tool_calling", "tool_calling_not_supported"):
        return True
    message = error.get("message")
    return (
        isinstance(message, str)
        and re.search(
            r"(?:does not support|doesn't support|unsupported)\s+(?:the\s+)?"
            r"(?:function calling|tool calling|tools\b)|"
            r"(?:function calling|tool calling|tools)\s+(?:is |are )?not supported",
            message,
            re.IGNORECASE,
        )
        is not None
    )


def _read_payload(response: Response, *, tools_enabled: bool = False) -> dict:
    try:
        payload = response.json()
    except (ValueError, RecursionError):
        raise LLMResponseError("模型响应含有无效的 JSON") from None

    if not isinstance(payload, dict):
        raise LLMResponseError("模型响应必须为 JSON 对象")
    error = payload.get("error")
    if error is not None:
        if isinstance(error, dict) and error.get("code") in _CONTENT_BLOCK_CODES:
            raise LLMRefusalError("模型服务拦截了请求或回复")
        if tools_enabled and _tools_unsupported(error):
            raise LLMToolUnsupportedError("模型服务不支持此请求的工具调用")
        raise LLMRequestError("模型服务报告生成失败")
    return payload


def _read_text(choices: object, usage: TokenUsage | None) -> str:
    _, message = _read_message(choices, usage)
    return _require_text(message, usage)


def _read_message(
    choices: object, usage: TokenUsage | None, *, allow_tools: bool = False
) -> tuple[str, dict]:
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise LLMResponseError("模型响应缺少有效的候选结果", usage=usage)

    choice = choices[0]
    finish_reason = choice.get("finish_reason")
    if finish_reason == "length":
        raise LLMTruncatedError("模型输出达到限额，响应被截断", usage=usage)
    if finish_reason == "content_filter":
        raise LLMRefusalError("模型服务拦截了回复", usage=usage)
    if finish_reason != "stop" and not (allow_tools and finish_reason == "tool_calls"):
        raise LLMResponseError("模型响应未正常完成", usage=usage)

    message = choice.get("message")
    if not isinstance(message, dict):
        raise LLMResponseError("模型响应缺少有效的消息", usage=usage)
    refusal = message.get("refusal")
    if refusal is not None:
        if not isinstance(refusal, str):
            raise LLMResponseError("模型拒绝字段无效", usage=usage)
        if refusal.strip():
            raise LLMRefusalError("模型拒绝回答", usage=usage)
    return finish_reason, message


def _require_text(message: dict, usage: TokenUsage | None) -> str:
    text = message.get("content")
    if not isinstance(text, str) or not text.strip():
        raise LLMResponseError("模型响应缺少可用文本", usage=usage)
    return text


def _reject_json_constant(value: str) -> None:
    raise ValueError("工具参数包含非标准 JSON 常量")


def _read_tool_calls(
    calls: object, tool_names: set[str], usage: TokenUsage | None
) -> tuple[ToolCall, ...]:
    if not tool_names:
        raise LLMResponseError("工具未启用时模型返回了工具调用", usage=usage)
    if not isinstance(calls, list) or not calls:
        raise LLMResponseError("模型响应缺少工具调用", usage=usage)

    requests = []
    seen_ids: set[str] = set()
    for call in calls:
        if not isinstance(call, dict) or call.get("type") != "function":
            raise LLMResponseError("模型工具调用类型无效", usage=usage)
        call_id = call.get("id")
        if not isinstance(call_id, str) or not call_id.strip():
            raise LLMResponseError("模型工具调用缺少有效 ID", usage=usage)
        if call_id in seen_ids:
            raise LLMResponseError("模型工具调用 ID 重复", usage=usage)
        function = call.get("function")
        if not isinstance(function, dict):
            raise LLMResponseError("模型工具调用缺少函数对象", usage=usage)
        name = function.get("name")
        if not isinstance(name, str) or name not in tool_names:
            raise LLMResponseError("模型请求了未声明的工具", usage=usage)
        raw_arguments = function.get("arguments")
        if not isinstance(raw_arguments, str):
            raise LLMResponseError("模型工具参数必须为 JSON 字符串", usage=usage)
        try:
            arguments = json.loads(raw_arguments, parse_constant=_reject_json_constant)
        except (ValueError, RecursionError):
            raise LLMResponseError("模型工具参数含有无效的 JSON", usage=usage) from None
        if not isinstance(arguments, dict):
            raise LLMResponseError("模型工具参数必须解码为 JSON 对象", usage=usage)
        seen_ids.add(call_id)
        requests.append(ToolCall(call_id, name, arguments))
    return tuple(requests)


def _read_usage(usage: object) -> TokenUsage | None:
    if usage is None:
        return None
    if not isinstance(usage, dict):
        raise LLMResponseError("模型用量必须为 JSON 对象")

    input_tokens = usage.get("prompt_tokens")
    output_tokens = usage.get("completion_tokens")
    total_tokens = usage.get("total_tokens")
    for count in (input_tokens, output_tokens, total_tokens):
        if type(count) is not int or count < 0:
            raise LLMResponseError("模型用量必须包含三个非负整数计数")
    return TokenUsage(input_tokens, output_tokens, total_tokens)
