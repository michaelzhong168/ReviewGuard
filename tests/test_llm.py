"""通过 HTTPS 替身验证模型调用契约。"""

import json
import traceback
from http.client import HTTPSConnection
from unittest.mock import Mock

import pytest

from reviewguard.config import load_config
from reviewguard.llm import (
    LLMRequestError,
    LLMResponseError,
    LLMResult,
    LLMTimeoutError,
    TokenUsage,
    generate_text,
)


FAKE_KEY = "fake-review-key"
WORKSPACE_ID = "llm-test-workspace"
PROMPT = "用中文回答"


@pytest.fixture
def request_and_response(monkeypatch: pytest.MonkeyPatch) -> tuple[Mock, Mock]:
    connection = Mock(spec=HTTPSConnection)
    response = connection.getresponse.return_value
    response.status = 200
    connect = Mock(return_value=connection)
    monkeypatch.setattr("reviewguard.llm.HTTPSConnection", connect)
    return connect, response


def generate(workspace_id: str = WORKSPACE_ID) -> LLMResult:
    config = load_config(
        overrides={
            "REVIEWGUARD_API_KEY": FAKE_KEY,
            "REVIEWGUARD_TIMEOUT_SECONDS": "2.5",
        }
    )
    return generate_text(
        config, workspace_id=workspace_id, model="qwen4-max", prompt=PROMPT
    )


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


def test_sends_request_and_returns_text_with_usage(request_and_response) -> None:
    connect, response = request_and_response
    response.read.return_value = json.dumps(
        completed({"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7})
    ).encode()

    assert generate() == LLMResult("你好", TokenUsage(5, 2, 7))

    connect.assert_called_once_with(
        f"{WORKSPACE_ID}.cn-beijing.maas.aliyuncs.com", timeout=2.5
    )
    connection = connect.return_value
    connection.request.assert_called_once()
    request = connection.request.call_args
    assert request.args == ("POST", "/compatible-mode/v1/chat/completions")
    assert json.loads(request.kwargs["body"]) == {
        "model": "qwen4-max",
        "messages": [{"role": "user", "content": PROMPT}],
        "stream": False,
    }
    assert request.kwargs["headers"] == {
        "Authorization": f"Bearer {FAKE_KEY}",
        "Content-Type": "application/json",
    }
    response.close.assert_called_once_with()
    connection.close.assert_called_once_with()


@pytest.mark.parametrize("null_usage", [True, False])
def test_optional_usage(request_and_response, null_usage: bool) -> None:
    _, response = request_and_response
    payload = completed()
    if not null_usage:
        del payload["usage"]
    response.read.return_value = json.dumps(payload).encode()

    assert generate() == LLMResult("你好", None)


@pytest.mark.parametrize("phase", ["request", "read"])
def test_timeout_is_distinct_and_redacted(request_and_response, phase: str) -> None:
    connect, response = request_and_response
    operation = connect.return_value.request if phase == "request" else response.read
    operation.side_effect = TimeoutError(FAKE_KEY)

    with pytest.raises(LLMTimeoutError) as error:
        generate()

    assert FAKE_KEY not in "".join(traceback.format_exception(error.value))
    connect.return_value.close.assert_called_once_with()


@pytest.mark.parametrize("status", [302, 401, 429, 503])
def test_http_failure_uses_only_status(request_and_response, status: int) -> None:
    connect, response = request_and_response
    response.status = status

    with pytest.raises(LLMRequestError, match=str(status)) as error:
        generate()

    response.read.assert_not_called()
    assert FAKE_KEY not in str(error.value)
    connect.assert_called_once()


def test_connection_failure_is_redacted(request_and_response) -> None:
    connect, _ = request_and_response
    connect.return_value.request.side_effect = OSError(FAKE_KEY)

    with pytest.raises(LLMRequestError) as error:
        generate()

    assert FAKE_KEY not in "".join(traceback.format_exception(error.value))


def test_error_envelope_is_a_service_error(request_and_response) -> None:
    _, response = request_and_response
    response.read.return_value = json.dumps(
        {"error": {"message": FAKE_KEY}}
    ).encode()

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
        json.dumps(completed({"prompt_tokens": True, "completion_tokens": 2, "total_tokens": 3})).encode(),
        json.dumps(completed({"prompt_tokens": 5, "completion_tokens": -1, "total_tokens": 4})).encode(),
        json.dumps(completed({"prompt_tokens": 5})).encode(),
    ],
)
def test_rejects_invalid_response(request_and_response, body: bytes) -> None:
    _, response = request_and_response
    response.read.return_value = body

    with pytest.raises(LLMResponseError) as error:
        generate()

    assert FAKE_KEY not in "".join(traceback.format_exception(error.value))


@pytest.mark.parametrize("workspace_id", ["", "-bad", "bad-", "other.example", "bad/host"])
def test_invalid_workspace_never_sends_request(request_and_response, workspace_id: str) -> None:
    connect, _ = request_and_response

    with pytest.raises(ValueError, match="业务空间 ID"):
        generate(workspace_id)

    connect.assert_not_called()
