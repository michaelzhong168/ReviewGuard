"""发起单次阿里云百炼请求并读取生成内容与模型用量。"""

import logging
from collections.abc import Iterator
from contextvars import ContextVar
from dataclasses import dataclass

from httpx import URL, InvalidURL, Response, SyncByteStream
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    DefaultHttpxClient,
    OpenAI,
    omit,
)
from openai.types.chat import ChatCompletionMessageParam

from reviewguard.config.settings import ConfigError, ReviewConfig


class _BailianClient(OpenAI):
    @property
    def default_headers(self) -> dict[str, str]:
        # 由 SDK 根据显式凭据生成认证头。百炼请求不继承 OpenAI 环境请求头。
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


class LLMTimeoutError(LLMRequestError):
    """请求发送或读取时超过套接字超时。"""


@dataclass(frozen=True)
class TokenUsage:
    """服务报告的输入、输出和总 Token 数。"""

    input_tokens: int
    output_tokens: int
    total_tokens: int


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


def _bound_response(response: Response) -> None:
    if (
        response.headers.get("content-encoding", "identity").strip().lower()
        != "identity"
    ):
        raise LLMResponseError("模型响应使用了不支持的压缩编码")
    if response.is_stream_consumed:
        if len(response.content) > _MAX_RESPONSE_BYTES:
            raise LLMResponseTooLargeError("模型响应超过字节上限")
    else:
        assert isinstance(response.stream, SyncByteStream)
        response.stream = _BoundedResponseStream(response.stream)


class LLMTruncatedError(LLMResponseError):
    """模型达到输出限额，响应内容不完整。"""


class LLMRefusalError(LLMResponseError):
    """模型拒绝回答，或百炼拦截了请求或回复。"""


@dataclass(frozen=True)
class LLMResult:
    """模型生成的文本及可选用量。"""

    text: str
    usage: TokenUsage | None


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
    if config.base_url is None:
        raise ConfigError("模型调用需要配置 LLM_BASE_URL")

    try:
        base_url = URL(config.base_url)
    except InvalidURL:
        raise ConfigError("LLM_BASE_URL 地址无效") from None

    if base_url.userinfo or base_url.query or base_url.fragment:
        raise ConfigError("LLM_BASE_URL 地址不得包含凭据、查询参数或片段")

    messages: list[ChatCompletionMessageParam] = []
    if system_prompt is not None:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    # SDK 的 DEBUG 记录可能包含请求内容。仅抑制当前审查调用的记录。
    logging.getLogger("openai._base_client").addFilter(_filter_sdk_log)
    log_scope = _model_request_active.set(True)
    try:
        with _BailianClient(
            api_key=config.api_key.get_secret_value(),
            base_url=base_url,
            timeout=config.timeout_seconds,
            max_retries=0,
            http_client=DefaultHttpxClient(
                follow_redirects=False,
                trust_env=False,
                headers={"Accept-Encoding": "identity"},
                event_hooks={"response": [_bound_response]},
            ),
        ) as client:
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
    except APITimeoutError:
        raise LLMTimeoutError("模型请求超时") from None
    except APIStatusError as error:
        if error.status_code == 400 and error.code in _CONTENT_BLOCK_CODES:
            raise LLMRefusalError("模型服务拦截了请求或回复") from None
        raise LLMRequestError(f"模型服务返回 HTTP {error.status_code}") from None
    except APIConnectionError as error:
        if isinstance(error.__cause__, LLMResponseError):
            raise error.__cause__ from None
        raise LLMRequestError("模型网络请求失败") from None
    finally:
        _model_request_active.reset(log_scope)

    try:
        payload = response.http_response.json()
    except (ValueError, RecursionError):
        raise LLMResponseError("模型响应含有无效的 JSON") from None

    if not isinstance(payload, dict):
        raise LLMResponseError("模型响应必须为 JSON 对象")
    error = payload.get("error")
    if error is not None:
        if isinstance(error, dict) and error.get("code") in _CONTENT_BLOCK_CODES:
            raise LLMRefusalError("模型服务拦截了请求或回复")
        raise LLMRequestError("模型服务报告生成失败")

    usage = _read_usage(payload.get("usage"))
    return LLMResult(_read_text(payload.get("choices"), usage), usage)


def _read_text(choices: object, usage: TokenUsage | None) -> str:
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise LLMResponseError("模型响应缺少有效的候选结果", usage=usage)

    choice = choices[0]
    finish_reason = choice.get("finish_reason")
    if finish_reason == "length":
        raise LLMTruncatedError("模型输出达到限额，响应被截断", usage=usage)
    if finish_reason == "content_filter":
        raise LLMRefusalError("模型服务拦截了回复", usage=usage)
    if finish_reason != "stop":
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
    text = message.get("content")
    if not isinstance(text, str) or not text.strip():
        raise LLMResponseError("模型响应缺少可用文本", usage=usage)
    return text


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
