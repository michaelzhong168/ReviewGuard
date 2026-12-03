"""用真实 Git、百炼 SDK 和离线传输验证装配后的审查入口。"""

import json
from collections.abc import Callable
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest

from reviewguard.bootstrap import run_review
from reviewguard.schemas.review import (
    CommitRange,
    ReviewRequest,
    ReviewStatus,
    ReviewTokenUsage,
    StagedChanges,
)

MODEL = "qwen3.7-plus"
OVERRIDES = {
    "DASHSCOPE_API_KEY": "synthetic-key",
    "LLM_BASE_URL": "https://example.invalid/compatible-mode/v1",
}
STAGED = ReviewRequest(repository_id="example", source=StagedChanges(kind="staged"))
USAGE = ReviewTokenUsage(input_tokens=11, output_tokens=5, total_tokens=16)


def success(text: str, finish_reason: str = "stop") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [{"finish_reason": finish_reason, "message": {"content": text}}],
            "usage": {
                "prompt_tokens": USAGE.input_tokens,
                "completion_tokens": USAGE.output_tokens,
                "total_tokens": USAGE.total_tokens,
            },
        },
    )


def test_staged_review_excludes_unstaged_content(
    repository_path: Path, git_command: Callable[..., bytes], transport: Mock
) -> None:
    # 暂存一版文件后继续修改，核对实际模型请求只包含暂存版本。
    sample = repository_path / "sample.txt"
    sample.write_text("staged only\n")
    git_command("add", "sample.txt")
    sample.write_text("unstaged only\n")
    transport.return_value = success(
        json.dumps(
            {
                "findings": [
                    {
                        "severity": "P2",
                        "title": "状态说明不完整",
                        "description": "加载结束后仍缺少最终状态说明",
                        "location": {
                            "path": "sample.txt",
                            "side": "head",
                            "start_line": 1,
                            "end_line": 1,
                        },
                    }
                ]
            }
        )
    )

    report = run_review(
        repository_path,
        STAGED,
        model=MODEL,
        overrides=OVERRIDES,
        max_output_tokens=300,
    )

    assert report.status == ReviewStatus.COMPLETED
    assert report.snapshot is not None and report.snapshot.head.kind == "index"
    assert len(report.findings) == 1
    assert report.findings[0].location.start_line == 1
    assert report.usage == USAGE
    assert sample.read_text() == "unstaged only\n"
    transport.assert_called_once()
    request = transport.call_args.args[0]
    body = json.loads(request.content)
    assert body["response_format"] == {"type": "json_object"}
    assert body["max_completion_tokens"] == 300
    system, user = body["messages"]
    assert system["role"] == "system"
    assert user["role"] == "user"
    assert "staged only" in user["content"]
    assert "unstaged only" not in user["content"]
    assert "staged only" not in system["content"]


def test_empty_staged_review_does_not_need_model_configuration(
    repository_path: Path, transport: Mock
) -> None:
    # 清除模型配置后调用装配入口，核对空暂存差异可以直接返回。
    report = run_review(
        repository_path, STAGED, model=MODEL, overrides={"DASHSCOPE_API_KEY": ""}
    )

    assert report.status == ReviewStatus.EMPTY_DIFF
    assert report.issue is None
    assert report.usage is None
    transport.assert_not_called()


def test_staged_binary_change_is_partial_without_model(
    repository_path: Path, git_command: Callable[..., bytes], transport: Mock
) -> None:
    # 只暂存二进制改动，核对其被标记为跳过且模型没有收到请求。
    (repository_path / "sample.bin").write_bytes(b"\0\xff")
    git_command("add", "sample.bin")

    report = run_review(repository_path, STAGED, model=MODEL, overrides=OVERRIDES)

    assert report.status == ReviewStatus.PARTIAL
    assert report.issue is not None
    assert report.issue.code == "no_reviewable_changes"
    transport.assert_not_called()


@pytest.mark.parametrize(
    ("response", "status", "issue", "usage"),
    [
        (success('{"findings":[]}'), ReviewStatus.COMPLETED, None, USAGE),
        (
            success("{", "length"),
            ReviewStatus.FAILED,
            ("model", "model_truncated"),
            USAGE,
        ),
        (
            success("invalid JSON"),
            ReviewStatus.FAILED,
            ("parse", "invalid_json"),
            USAGE,
        ),
        (
            httpx.ConnectError("synthetic transport detail"),
            ReviewStatus.FAILED,
            ("model", "model_request_failed"),
            None,
        ),
    ],
)
def test_commit_review_distinguishes_no_findings_and_model_failure(
    repository_path: Path,
    git_command: Callable[..., bytes],
    transport: Mock,
    response: httpx.Response | Exception,
    status: ReviewStatus,
    issue: tuple[str, str] | None,
    usage: ReviewTokenUsage | None,
) -> None:
    # 对同一提交范围模拟空发现和模型故障，检查结论与诊断是否区分开。
    (repository_path / "sample.txt").write_text("after\n")
    git_command("commit", "-qam", "update text")
    request = ReviewRequest(
        repository_id="example",
        source=CommitRange(kind="commits", base="HEAD^", head="HEAD"),
    )
    if isinstance(response, Exception):
        transport.side_effect = response
    else:
        transport.return_value = response

    report = run_review(repository_path, request, model=MODEL, overrides=OVERRIDES)

    assert report.status == status
    assert report.snapshot is not None and report.snapshot.head.kind == "commit"
    assert not report.findings
    assert report.usage == usage
    actual_issue = (report.issue.stage, report.issue.code) if report.issue else None
    assert actual_issue == issue
    assert "synthetic transport detail" not in report.model_dump_json()
    transport.assert_called_once()


def test_input_budget_omits_large_changes_and_preserves_reviewed_results(
    repository_path: Path, git_command: Callable[..., bytes], transport: Mock
) -> None:
    # 让部分改动超过输入预算，核对报告标记部分覆盖且保留已审查的结果。
    (repository_path / "sample.txt").write_text("small change\n" + "x" * 5000 + "\n")
    git_command("add", "sample.txt")
    transport.return_value = success('{"findings":[]}')

    report = run_review(
        repository_path,
        STAGED,
        model=MODEL,
        overrides=OVERRIDES,
        max_input_bytes=4096,
    )

    assert report.status == ReviewStatus.PARTIAL
    assert report.issue is not None
    assert report.issue.code == "input_coverage_limited"
    assert report.usage == USAGE
    transport.assert_called_once()
    body = json.loads(transport.call_args.args[0].content)
    assert "small change" in body["messages"][1]["content"]
    assert "x" * 5000 not in body["messages"][1]["content"]
