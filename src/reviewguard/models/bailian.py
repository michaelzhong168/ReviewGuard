"""发起单次阿里云百炼文本请求并读取模型用量。"""

import logging
from contextvars import ContextVar
from dataclasses import dataclass

from httpx import URL, InvalidURL
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    DefaultHttpxClient,
    OpenAI,
)

from reviewguard.config.settings import ConfigError, ReviewConfig


class _BailianClient(OpenAI):
    @property
    def default_headers(self) -> dict[str, str]:
        # 由 SDK 根据显式凭据生成认证头。百炼请求不继承 OpenAI 环境请求头。
        return self.auth_headers


_model_request_active = ContextVar("reviewguard_model_request_active", default=False)


def _filter_sdk_log(record: logging.LogRecord) -> bool:
    return not (_model_request_active.get() and record.levelno <= logging.DEBUG)


class LLMRequestError(RuntimeError):
    """网络请求失败，或服务报告生成失败。"""


class LLMTimeoutError(LLMRequestError):
    """请求发送或读取时超过套接字超时。"""


class LLMResponseError(RuntimeError):
    """响应缺少可用的完整文本，或响应字段无效。"""


@dataclass(frozen=True)
class TokenUsage:
    """服务报告的输入、输出和总 Token 数。"""

    input_tokens: int
    output_tokens: int
    total_tokens: int


@dataclass(frozen=True)
class LLMResult:
    """模型生成的文本及可选用量。"""

    text: str
    usage: TokenUsage | None


def generate_text(config: ReviewConfig, *, model: str, prompt: str) -> LLMResult:
    """通过配置中的百炼基础地址同步生成文本。"""
    if config.base_url is None:
        raise ConfigError("模型调用需要配置 LLM_BASE_URL")

    try:
        base_url = URL(config.base_url)
    except InvalidURL:
        raise ConfigError("LLM_BASE_URL 地址无效") from None

    if base_url.userinfo or base_url.query or base_url.fragment:
        raise ConfigError("LLM_BASE_URL 地址不得包含凭据、查询参数或片段")

    # SDK 的 DEBUG 记录可能包含请求内容。仅抑制当前审查调用的记录。
    logging.getLogger("openai._base_client").addFilter(_filter_sdk_log)
    log_scope = _model_request_active.set(True)
    try:
        with _BailianClient(
            api_key=config.api_key.get_secret_value(),
            base_url=base_url,
            timeout=config.timeout_seconds,
            max_retries=0,
            http_client=DefaultHttpxClient(follow_redirects=False, trust_env=False),
        ) as client:
            response = client.chat.completions.with_raw_response.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                stream=False,
            )
    except APITimeoutError:
        raise LLMTimeoutError("模型请求超时") from None
    except APIStatusError as error:
        raise LLMRequestError(f"模型服务返回 HTTP {error.status_code}") from None
    except APIConnectionError:
        raise LLMRequestError("模型网络请求失败") from None
    finally:
        _model_request_active.reset(log_scope)

    try:
        payload = response.http_response.json()
    except (ValueError, RecursionError):
        raise LLMResponseError("模型响应含有无效的 JSON") from None

    if not isinstance(payload, dict):
        raise LLMResponseError("模型响应必须为 JSON 对象")
    if payload.get("error") is not None:
        raise LLMRequestError("模型服务报告生成失败")

    return LLMResult(
        _read_text(payload.get("choices")), _read_usage(payload.get("usage"))
    )


def _read_text(choices: object) -> str:
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise LLMResponseError("模型响应缺少有效的候选结果")

    choice = choices[0]
    if choice.get("finish_reason") != "stop":
        raise LLMResponseError("模型响应未正常完成")
    message = choice.get("message")
    if not isinstance(message, dict):
        raise LLMResponseError("模型响应缺少有效的消息")
    text = message.get("content")
    if not isinstance(text, str) or not text.strip():
        raise LLMResponseError("模型响应缺少可用文本")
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
