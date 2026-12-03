"""经真实 SDK 和解析器验证固定的合成审查响应。"""

import json
import traceback
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest

from reviewguard.config.settings import load_config
from reviewguard.models.bailian import (
    LLMRefusalError,
    LLMRequestError,
    LLMResult,
    LLMTruncatedError,
    TokenUsage,
    generate_json,
)
from reviewguard.review.output import ReviewOutputError, parse_findings
from reviewguard.schemas.review import DiffSide, Severity, VerificationStatus

PROMPT = '请以 JSON 输出，空结果使用 {"findings":[]}。'
REDACTED_TEXT = "synthetic-private-response"


@pytest.fixture(scope="module")
def responses() -> dict:
    return json.loads(
        (Path(__file__).parent / "fixtures" / "model-review-responses.json").read_text(
            encoding="utf-8"
        )
    )


def generate(max_output_tokens: int = 256) -> LLMResult:
    config = load_config(
        overrides={
            "DASHSCOPE_API_KEY": "synthetic-test-key",
            "LLM_BASE_URL": "https://example.invalid/compatible-mode/v1",
        }
    )
    return generate_json(
        config, model="qwen3.7-plus", prompt=PROMPT, max_output_tokens=max_output_tokens
    )


def test_requests_json_object_and_parses_findings(
    transport: Mock, responses: dict
) -> None:
    # 记录 SDK 请求格式，并将合成 JSON 响应解析为结构化发现。
    transport.return_value = httpx.Response(200, json=responses["valid_findings"])

    result = generate()
    findings = parse_findings(result.text)

    transport.assert_called_once()
    assert json.loads(transport.call_args.args[0].content) == {
        "model": "qwen3.7-plus",
        "messages": [{"role": "user", "content": PROMPT}],
        "stream": False,
        "response_format": {"type": "json_object"},
        "max_completion_tokens": 256,
    }
    assert result.usage == TokenUsage(27, 88, 115)
    first, second = findings
    assert first.severity is Severity.P2
    assert first.title == "空名称"
    assert first.location.path == "render.py"
    assert first.location.side is DiffSide.HEAD
    assert (first.location.start_line, first.location.end_line) == (4, 5)
    assert second.severity is Severity.P3
    assert second.location.side is DiffSide.BASE
    assert all(
        finding.verification is VerificationStatus.UNVERIFIED for finding in findings
    )


def test_explicit_empty_list_is_success(transport: Mock, responses: dict) -> None:
    # 模型明确返回空发现列表时，应生成有效的空结果。
    transport.return_value = httpx.Response(200, json=responses["no_findings"])

    assert parse_findings(generate().text) == []
    transport.assert_called_once()


@pytest.mark.parametrize("code", ["invalid_json", "invalid_fields"])
def test_rejects_invalid_output_without_retry_or_payload_in_error(
    transport: Mock, responses: dict, code: str
) -> None:
    # 提供非法输出，核对适配器不重试且诊断不会暴露响应内容。
    transport.return_value = httpx.Response(200, json=responses[code])

    result = generate()
    with pytest.raises(ReviewOutputError) as error:
        parse_findings(result.text)

    assert error.value.code == (
        "invalid_json" if code == "invalid_json" else "invalid_findings"
    )
    assert REDACTED_TEXT not in "".join(traceback.format_exception(error.value))
    if code == "invalid_fields":
        assert result.usage == TokenUsage(27, 18, 45)
    transport.assert_called_once()


@pytest.mark.parametrize(
    "text", ["[]", "null", "{}", '{"findings":null}', '{"findings":[],"details":true}']
)
def test_requires_exact_findings_object(text: str) -> None:
    # 用参数化输入覆盖缺少字段、字段类型错误等不符合结构契约的内容。
    with pytest.raises(ReviewOutputError) as error:
        parse_findings(text)

    assert error.value.code == "invalid_findings"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        (
            "location",
            {"path": "render.py", "side": "head", "start_line": 5, "end_line": 4},
        ),
        (
            "location",
            {"path": "render.py", "side": "head", "start_line": "4", "end_line": 5},
        ),
        ("verification", "confirmed"),
        ("verification", "rejected"),
    ],
)
def test_invalid_item_rejects_entire_list(
    responses: dict, field: str, value: object
) -> None:
    # 在有效列表中混入非法发现，确认解析器会拒绝整份输出。
    payload = json.loads(
        responses["valid_findings"]["choices"][0]["message"]["content"]
    )
    payload["findings"][1][field] = value

    with pytest.raises(ReviewOutputError) as error:
        parse_findings(json.dumps(payload))

    assert error.value.code == "invalid_findings"


@pytest.mark.parametrize(
    ("fixture_key", "error_type", "usage"),
    [
        ("truncated", LLMTruncatedError, TokenUsage(27, 12, 39)),
        ("refused", LLMRefusalError, TokenUsage(27, 3, 30)),
    ],
)
def test_incomplete_responses_preserve_usage_without_retry(
    transport: Mock,
    responses: dict,
    fixture_key: str,
    error_type: type,
    usage: TokenUsage,
) -> None:
    # 模拟输出截断和模型拒绝，核对两种异常都保留已收到的用量且不会重试。
    transport.return_value = httpx.Response(200, json=responses[fixture_key])

    with pytest.raises(error_type) as error:
        generate()

    assert error.value.usage == usage
    assert REDACTED_TEXT not in "".join(traceback.format_exception(error.value))
    transport.assert_called_once()


def test_service_failure_remains_a_request_error(
    transport: Mock, responses: dict
) -> None:
    # 模拟供应商请求失败，避免把传输问题归到输出解析阶段。
    transport.return_value = httpx.Response(503, json=responses["service_failure"])

    with pytest.raises(LLMRequestError, match="503") as error:
        generate()

    assert REDACTED_TEXT not in "".join(traceback.format_exception(error.value))
    transport.assert_called_once()


@pytest.mark.parametrize("status", [200, 400])
def test_content_policy_response_is_a_refusal(transport: Mock, status: int) -> None:
    # 模拟供应商的内容策略响应，核对适配器统一标记为拒绝。
    transport.return_value = httpx.Response(
        status,
        json={"error": {"code": "data_inspection_failed", "message": REDACTED_TEXT}},
    )

    with pytest.raises(LLMRefusalError) as error:
        generate()

    assert REDACTED_TEXT not in "".join(traceback.format_exception(error.value))
    transport.assert_called_once()


@pytest.mark.parametrize("limit", [0, -1, True])
def test_invalid_output_budget_never_sends_request(transport: Mock, limit: int) -> None:
    # 设置非法输出预算，确认失败发生在 SDK 发起请求之前。
    with pytest.raises(ValueError, match="正整数"):
        generate(limit)

    transport.assert_not_called()
