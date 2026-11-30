"""发起单次 OpenAI 文本请求并读取模型用量。"""

import json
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


def generate_text(config: ReviewConfig, *, model: str, prompt: str) -> LLMResult:
    """通过 Responses API 同步生成文本，超时以秒为单位应用于套接字操作。"""
    body = json.dumps({"model": model, "input": prompt, "store": False}).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {config.api_key.get_secret_value()}",
        "Content-Type": "application/json",
    }

    try:
        with closing(
            HTTPSConnection("api.openai.com", timeout=config.timeout_seconds)
        ) as connection:
            connection.request("POST", "/v1/responses", body=body, headers=headers)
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
    if payload.get("status") == "failed":
        raise LLMRequestError("模型服务报告生成失败")
    if payload.get("status") != "completed":
        raise LLMResponseError("模型响应未完成")

    return LLMResult(_read_text(payload.get("output")), _read_usage(payload.get("usage")))


def _read_text(output: object) -> str:
    if not isinstance(output, list):
        raise LLMResponseError("模型响应缺少有效的输出列表")

    text_parts: list[str] = []
    for item in output:
        if not isinstance(item, dict) or not isinstance(item.get("type"), str):
            raise LLMResponseError("模型输出项缺少有效的类型")
        if item["type"] != "message":
            continue

        content = item.get("content")
        if not isinstance(content, list):
            raise LLMResponseError("模型消息缺少有效的内容列表")
        for part in content:
            if not isinstance(part, dict):
                raise LLMResponseError("模型消息包含无效的内容项")
            if part.get("type") == "refusal":
                raise LLMResponseError("模型拒绝生成文本")
            if part.get("type") != "output_text" or not isinstance(part.get("text"), str):
                raise LLMResponseError("模型消息包含无效的文本项")
            text_parts.append(part["text"])

    text = "".join(text_parts)
    if not text.strip():
        raise LLMResponseError("模型响应缺少可用文本")
    return text


def _read_usage(usage: object) -> TokenUsage | None:
    if usage is None:
        return None
    if not isinstance(usage, dict):
        raise LLMResponseError("模型用量必须为 JSON 对象")

    input_tokens = usage.get("input_tokens")
    output_tokens = usage.get("output_tokens")
    total_tokens = usage.get("total_tokens")
    for count in (input_tokens, output_tokens, total_tokens):
        if type(count) is not int or count < 0:
            raise LLMResponseError("模型用量必须包含三个非负整数计数")
    return TokenUsage(input_tokens, output_tokens, total_tokens)
