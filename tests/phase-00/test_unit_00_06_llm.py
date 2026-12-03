"""通过 HTTP 传输替身离线验证 SDK 与模型调用契约。"""

import json
import traceback
from unittest.mock import Mock

import httpx
import pytest

from reviewguard.config.settings import ConfigError, load_config
from reviewguard.models.bailian import (
    LLMRequestError,
    LLMResponseError,
    LLMResult,
    LLMTimeoutError,
    TokenUsage,
    generate_text,
)

FAKE_KEY = "fake-review-key"
BASE_URL = (
    "https://llm-test-workspace.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1"
)
PROMPT = "用中文回答"


def generate() -> LLMResult:
    config = load_config(
        overrides={
            "DASHSCOPE_API_KEY": FAKE_KEY,
            "LLM_BASE_URL": BASE_URL,
            "REVIEWGUARD_TIMEOUT_SECONDS": "2.5",
        }
    )
    return generate_text(config, model="qwen4-max", prompt=PROMPT)


def completed(usage: dict[str, object] | None = None) -> dict[str, object]:
    return {
        "choices": [
            {
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": "你好",
                    "reasoning_content": "内部思考",
                },
            },
        ],
        "usage": usage,
    }


def test_sends_request_and_returns_text_with_usage(transport: Mock) -> None:
    # 通过真实 SDK 发送请求，由 HTTP 替身记录请求并返回文本和 Token 用量。
    transport.return_value = httpx.Response(
        200,
        json=completed({"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}),
    )

    assert generate() == LLMResult("你好", TokenUsage(5, 2, 7))

    transport.assert_called_once()
    request = transport.call_args.args[0]
    assert request.method == "POST"
    assert str(request.url) == f"{BASE_URL}/chat/completions"
    assert json.loads(request.content) == {
        "model": "qwen4-max",
        "messages": [{"role": "user", "content": PROMPT}],
        "stream": False,
    }
    assert request.headers["Authorization"] == f"Bearer {FAKE_KEY}"
    assert request.extensions["timeout"] == dict.fromkeys(
        ("connect", "read", "write", "pool"), 2.5
    )


@pytest.mark.parametrize("null_usage", [True, False])
def test_optional_usage(transport: Mock, null_usage: bool) -> None:
    # 比较缺少用量字段和显式返回 null 时的解析结果。
    payload = completed()
    if not null_usage:
        del payload["usage"]
    transport.return_value = httpx.Response(200, json=payload)

    assert generate() == LLMResult("你好", None)


@pytest.mark.parametrize("timeout", [httpx.ConnectTimeout, httpx.ReadTimeout])
def test_timeout_is_distinct_and_redacted(transport: Mock, timeout: type) -> None:
    # 模拟不同 HTTP 超时，核对统一的超时异常以及诊断脱敏。
    transport.side_effect = timeout(FAKE_KEY)

    with pytest.raises(LLMTimeoutError) as error:
        generate()

    assert FAKE_KEY not in "".join(traceback.format_exception(error.value))
    transport.assert_called_once()


@pytest.mark.parametrize("status", [302, 401, 429, 503])
def test_http_failure_uses_only_status(transport: Mock, status: int) -> None:
    # 供应商错误响应携带私有正文，调用方只需获得状态码。
    transport.return_value = httpx.Response(
        status,
        headers={"Location": "https://example.invalid/redirect"},
        json={"error": {"message": FAKE_KEY}},
    )

    with pytest.raises(LLMRequestError, match=str(status)) as error:
        generate()

    assert FAKE_KEY not in "".join(traceback.format_exception(error.value))
    transport.assert_called_once()


def test_connection_failure_is_redacted(transport: Mock) -> None:
    # 模拟连接异常，核对底层异常中的敏感文本没有进入诊断。
    transport.side_effect = httpx.ConnectError(FAKE_KEY)

    with pytest.raises(LLMRequestError) as error:
        generate()

    assert FAKE_KEY not in "".join(traceback.format_exception(error.value))
    transport.assert_called_once()


def test_error_envelope_is_a_service_error(transport: Mock) -> None:
    # 用 HTTP 200 包装服务错误，核对客户端仍识别出调用失败。
    transport.return_value = httpx.Response(200, json={"error": {"message": FAKE_KEY}})

    with pytest.raises(LLMRequestError) as error:
        generate()

    assert FAKE_KEY not in str(error.value)


@pytest.mark.parametrize(
    "body",
    [
        b"malformed fake-review-key",
        b"\xff",
        b"[]",
        b"{}",
        b'{"choices":[]}',
        b'{"choices":[null]}',
        b'{"choices":[{"finish_reason":"length","message":{"content":"partial"}}]}',
        b'{"choices":[{"finish_reason":"stop","message":null}]}',
        b'{"choices":[{"finish_reason":"stop","message":{"content":" "}}]}',
        b'{"choices":[{"finish_reason":"stop","message":{"content":8}}]}',
        json.dumps(
            completed(
                {"prompt_tokens": True, "completion_tokens": 2, "total_tokens": 3}
            )
        ).encode(),
        json.dumps(
            completed({"prompt_tokens": 5, "completion_tokens": -1, "total_tokens": 4})
        ).encode(),
        json.dumps(completed({"prompt_tokens": 5})).encode(),
    ],
)
def test_rejects_invalid_response(transport: Mock, body: bytes) -> None:
    # 提供异常响应体，确认适配器拒绝无法解析的模型结果。
    transport.return_value = httpx.Response(200, content=body)

    with pytest.raises(LLMResponseError) as error:
        generate()

    assert FAKE_KEY not in "".join(traceback.format_exception(error.value))


def test_missing_base_url_never_sends_request(
    transport: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 缺少模型服务地址时应在发起网络请求之前失败。
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    config = load_config(overrides={"DASHSCOPE_API_KEY": FAKE_KEY})

    with pytest.raises(ConfigError, match="LLM_BASE_URL"):
        generate_text(config, model="qwen4-max", prompt=PROMPT)

    transport.assert_not_called()


def test_sdk_does_not_inherit_openai_headers_or_log_payload(
    transport: Mock, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # 注入 OpenAI 环境变量与样例正文，检查百炼请求头和 SDK 日志。
    monkeypatch.setenv("OPENAI_ORG_ID", "synthetic-org")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "synthetic-project")
    monkeypatch.setenv(
        "OPENAI_CUSTOM_HEADERS",
        "Authorization: Bearer synthetic-other-key\nX-Synthetic-Audit: demo",
    )
    caplog.set_level("DEBUG", logger="openai")
    transport.return_value = httpx.Response(200, json=completed())

    generate()

    headers = transport.call_args.args[0].headers
    assert headers["Authorization"] == f"Bearer {FAKE_KEY}"
    assert "OpenAI-Organization" not in headers
    assert "OpenAI-Project" not in headers
    assert "X-Synthetic-Audit" not in headers
    assert PROMPT not in caplog.text
    assert FAKE_KEY not in caplog.text


def test_invalid_sdk_url_fails_without_exposing_raw_value(transport: Mock) -> None:
    # 模拟 SDK 拒绝服务地址，核对报错中没有原始配置值。
    sensitive = "synthetic-sensitive-port"
    config = load_config(
        overrides={
            "DASHSCOPE_API_KEY": FAKE_KEY,
            "LLM_BASE_URL": f"https://example.invalid:{sensitive}/compatible-mode/v1",
        }
    )

    with pytest.raises(ConfigError, match="LLM_BASE_URL") as error:
        generate_text(config, model="qwen4-max", prompt=PROMPT)

    assert sensitive not in "".join(traceback.format_exception(error.value))
    transport.assert_not_called()


@pytest.mark.parametrize("status", [200, 503])
def test_stops_reading_oversized_http_body(transport: Mock, status: int) -> None:
    # 逐块模拟过大的响应体，核对达到上限后立即停止读取。
    class Body(httpx.SyncByteStream):
        closed = False
        exhausted = False

        def __iter__(self):
            yield b"x" * (1024 * 1024 + 1)
            self.exhausted = True
            yield b"unneeded response data"

        def close(self) -> None:
            self.closed = True

    body = Body()
    transport.return_value = httpx.Response(status, stream=body)

    with pytest.raises(LLMResponseError, match="响应超过字节上限"):
        generate()

    assert body.closed
    assert not body.exhausted
    transport.assert_called_once()
