"""发起单次 阿里云百炼文本请求并读取模型用量。"""

import json
import re
from contextlib import closing
from dataclasses import dataclass
from http.client import HTTPException, HTTPSConnection

from reviewguard.config import ReviewConfig


class LLMRequestError(RuntimeError):
    """HTTPS 请求失败，或服务报告生成失败。"""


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


def generate_text(
    config: ReviewConfig, *, workspace_id: str, model: str, prompt: str
) -> LLMResult:
    """通过百炼华北 2（北京）业务空间同步生成文本。"""
    if not re.fullmatch(r"[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?", workspace_id):
        raise ValueError("百炼业务空间 ID 必须为有效的 DNS 标签")
    host = f"{workspace_id}.cn-beijing.maas.aliyuncs.com"
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
        }
    ).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {config.api_key.get_secret_value()}",
        "Content-Type": "application/json",
    }

    try:
        with closing(
            HTTPSConnection(host, timeout=config.timeout_seconds)
        ) as connection:
            connection.request(
                "POST", "/compatible-mode/v1/chat/completions", body=body, headers=headers
            )
            with closing(connection.getresponse()) as response:
                if not 200 <= response.status < 300:
                    raise LLMRequestError(f"模型服务返回 HTTP {response.status}")
                raw_response = response.read()
    except TimeoutError:
        raise LLMTimeoutError("模型请求超时") from None
    except (OSError, HTTPException, ValueError):
        raise LLMRequestError("模型 HTTPS 请求失败") from None

    try:
        payload = json.loads(raw_response)
    except (ValueError, RecursionError):
        raise LLMResponseError("模型响应含有无效的 JSON") from None

    if not isinstance(payload, dict):
        raise LLMResponseError("模型响应必须为 JSON 对象")
    if payload.get("error") is not None:
        raise LLMRequestError("模型服务报告生成失败")

    return LLMResult(_read_text(payload.get("choices")), _read_usage(payload.get("usage")))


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
