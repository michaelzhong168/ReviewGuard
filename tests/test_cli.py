"""经本地命令、真实 Git 与 SDK 替换传输验证审查入口。"""

import json
from collections.abc import Callable
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest
from typer.testing import CliRunner

from reviewguard.cli.main import app
from reviewguard.schemas.review import ReviewReport

runner = CliRunner()
API_KEY = "synthetic-cli-key"


@pytest.fixture
def review_repo(
    repository_path: Path,
    git_command: Callable[..., bytes],
    monkeypatch: pytest.MonkeyPatch,
) -> Path:
    sample = repository_path / "sample.txt"
    git_command("branch", "-M", "main")
    git_command("switch", "-c", "topic")
    sample.write_text("topic-only\n")
    git_command("commit", "-qam", "topic change")
    git_command("switch", "main")
    sample.write_text("main-only\n")
    git_command("commit", "-qam", "main change")
    git_command("switch", "topic")
    sample.write_text("index-only\n")
    git_command("add", "sample.txt")
    sample.write_text("worktree-only\n")
    (repository_path / "untracked.txt").write_text("untracked-only\n")

    monkeypatch.chdir(repository_path)
    monkeypatch.setenv("DASHSCOPE_API_KEY", API_KEY)
    monkeypatch.setenv("LLM_BASE_URL", "https://example.invalid/compatible-mode/v1")
    monkeypatch.setenv("LLM_MODEL", "cli-fixture-model")
    return repository_path


def _model_response(findings: list[dict]) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [
                {
                    "message": {"content": json.dumps({"findings": findings})},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
        },
    )


@pytest.mark.parametrize(
    ("args", "kind", "base_text", "head_text"),
    [
        (["--staged"], "staged", "topic-only", "index-only"),
        (["--unstaged"], "unstaged", "index-only", "worktree-only"),
        (["--base", "main"], "branch", "before", "topic-only"),
        (["--base", "main", "--head", "HEAD"], "commits", "main-only", "topic-only"),
    ],
)
def test_review_selects_only_the_requested_range(
    args: list[str],
    kind: str,
    base_text: str,
    head_text: str,
    review_repo: Path,
    git_command: Callable[..., bytes],
    transport: Mock,
) -> None:
    transport.return_value = _model_response([])
    index_tree = git_command("write-tree").strip().decode()
    index = (review_repo / ".git/index").read_bytes()
    head = git_command("rev-parse", "HEAD").strip().decode()
    merge_base = git_command("merge-base", "HEAD", "main").strip().decode()

    result = runner.invoke(app, [*args, "--format", "json"])

    assert result.exit_code == 0, result.output
    assert result.stderr == ""
    report = ReviewReport.model_validate_json(result.stdout)
    assert report.status == "completed"
    assert report.request.source.kind == kind
    assert report.findings == []
    assert report.usage is not None
    assert report.usage.total_tokens == 14
    assert report.snapshot is not None
    if kind == "branch":
        assert report.snapshot.base_commit == merge_base
    if kind == "unstaged":
        assert report.snapshot.base_index is not None
        assert report.snapshot.base_index.snapshot_id == index_tree
        assert report.snapshot.head.kind == "worktree"
    transport.assert_called_once()
    request = json.loads(transport.call_args.args[0].content)
    assert request["model"] == "cli-fixture-model"
    system_message, user_message = request["messages"]
    assert system_message["role"] == "system"
    assert {
        line["text"] for line in json.loads(user_message["content"])["diff_lines"]
    } == {base_text, head_text}
    assert all(value not in result.stdout for value in [API_KEY, base_text, head_text])
    assert (review_repo / ".git/index").read_bytes() == index
    assert git_command("rev-parse", "HEAD").strip().decode() == head
    assert (review_repo / "sample.txt").read_text() == "worktree-only\n"


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["--staged", "--unstaged"],
        ["--staged", "--base", "main"],
        ["--unstaged", "--head", "HEAD"],
        ["--head", "HEAD"],
        ["--base", " "],
        ["--base", "main", "--head", ""],
        ["--staged", "--format", "yaml"],
        ["--staged", "--model", " "],
    ],
)
def test_invalid_arguments_write_only_a_diagnostic(
    args: list[str], transport: Mock
) -> None:
    result = runner.invoke(app, args)

    assert result.exit_code == 2
    assert result.stdout == ""
    assert "Invalid value" in result.stderr
    transport.assert_not_called()


def test_empty_diff_needs_no_model_configuration(
    repository_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    transport: Mock,
) -> None:
    monkeypatch.chdir(repository_path)
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)

    result = runner.invoke(app, ["--staged", "--format", "json"])

    assert result.exit_code == 0, result.output
    assert result.stderr == ""
    assert json.loads(result.stdout)["status"] == "empty_diff"
    transport.assert_not_called()


def test_model_failure_emits_a_versioned_report_and_redacted_diagnostic(
    review_repo: Path,
    transport: Mock,
) -> None:
    transport.return_value = httpx.Response(
        503, json={"error": {"message": "private-provider-body"}}
    )

    result = runner.invoke(app, ["--staged", "--format", "json"])

    assert result.exit_code == 1, result.output
    report = json.loads(result.stdout)
    assert report["schema_version"] == "1.0"
    assert report["status"] == "failed"
    assert report["issue"]["code"] == "model_request_failed"
    assert "model_request_failed" in result.stderr
    assert all(
        secret not in result.output
        for secret in (API_KEY, "private-provider-body", "index-only")
    )
    transport.assert_called_once()


@pytest.mark.parametrize("output_format", ["markdown", "terminal"])
def test_readable_reports_show_only_located_findings(
    output_format: str,
    review_repo: Path,
    transport: Mock,
) -> None:
    finding = {
        "severity": "P2",
        "title": "计数未重置",
        "description": "空列表沿用旧值。",
        "location": {
            "path": "sample.txt",
            "side": "head",
            "start_line": 1,
            "end_line": 1,
        },
    }
    invalid_finding = dict(
        finding,
        title="越界候选",
        location={**finding["location"], "start_line": 50, "end_line": 50},
    )
    transport.return_value = _model_response([finding, finding, invalid_finding])

    result = runner.invoke(app, ["--staged", "--format", output_format])

    assert result.exit_code == 1, result.output
    assert result.stdout.count("计数未重置") == 1
    assert "越界候选" not in result.stdout
    assert "sample.txt:1" in result.stdout
    assert "finding_location_invalid" in result.stderr
    assert API_KEY not in result.output


def test_context_only_candidate_cannot_be_reported_as_a_changed_line(
    review_repo: Path,
    git_command: Callable[..., bytes],
    transport: Mock,
) -> None:
    sample = review_repo / "sample.txt"
    sample.write_text("original\ncontext\n")
    git_command("add", "sample.txt")
    git_command("commit", "-qm", "add context fixture")
    sample.write_text("changed\ncontext\n")
    git_command("add", "sample.txt")
    findings = [
        {
            "severity": "P2",
            "title": title,
            "description": "合成发现。",
            "location": {
                "path": "sample.txt",
                "side": "head",
                "start_line": start,
                "end_line": 2,
            },
        }
        for title, start in [("变更及上下文", 1), ("仅上下文", 2)]
    ]
    transport.return_value = _model_response(findings)

    result = runner.invoke(app, ["--staged", "--format", "json"])

    assert result.exit_code == 1, result.output
    report = ReviewReport.model_validate_json(result.stdout)
    assert [finding.title for finding in report.findings] == ["变更及上下文"]
    assert report.issue is not None
    assert report.issue.code == "finding_location_invalid"


def test_bad_git_reference_does_not_start_the_model(
    review_repo: Path, transport: Mock
) -> None:
    result = runner.invoke(app, ["--base", "not-a-real-ref", "--format", "json"])

    assert result.exit_code == 1, result.output
    report = ReviewReport.model_validate_json(result.stdout)
    assert report.snapshot is None
    assert report.issue is not None
    assert report.issue.code == "git_reference_invalid"
    assert "git_reference_invalid" in result.stderr
    assert "not-a-real-ref" not in result.stderr
    transport.assert_not_called()


def test_snapshot_directory_failure_is_reported(
    review_repo: Path, transport: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise PermissionError("private filesystem error")

    monkeypatch.setattr("reviewguard.tools.git.TemporaryDirectory", fail)
    result = runner.invoke(app, ["--staged", "--format", "json"])

    assert result.exit_code == 1
    report = ReviewReport.model_validate_json(result.stdout)
    assert report.status == "failed"
    assert report.issue is not None and report.issue.code == "git_capture_failed"
    assert "private filesystem error" not in result.output
    transport.assert_not_called()


def test_prompt_distinguishes_missing_final_newline(
    review_repo: Path, git_command: Callable[..., bytes], transport: Mock
) -> None:
    (review_repo / "sample.txt").write_bytes(b"topic-only")
    git_command("add", "sample.txt")
    transport.return_value = _model_response([])

    result = runner.invoke(app, ["--staged", "--format", "json"])

    assert result.exit_code == 0, result.output
    request = json.loads(transport.call_args.args[0].content)
    user_message = json.loads(request["messages"][1]["content"])
    assert [
        (item["text"], item["has_newline"]) for item in user_message["diff_lines"]
    ] == [
        ("topic-only", True),
        ("topic-only", False),
    ]


def test_unstaged_review_reports_excluded_git_filter(
    review_repo: Path, git_command: Callable[..., bytes], transport: Mock
) -> None:
    (review_repo / ".git/info/attributes").write_text("sample.txt filter=clean-rule\n")
    git_command("config", "filter.clean-rule.clean", "cat")

    result = runner.invoke(app, ["--unstaged", "--format", "json"])

    assert result.exit_code == 1
    report = ReviewReport.model_validate_json(result.stdout)
    assert report.status == "partial"
    assert report.issue is not None
    assert "外部 Git 过滤器" in report.issue.message
    assert "外部 Git 过滤器" in result.stderr
    assert report.findings == []
    transport.assert_not_called()


def test_cli_reports_model_response_size_limit(
    review_repo: Path, transport: Mock
) -> None:
    transport.return_value = httpx.Response(503, content=b"x" * (1024 * 1024 + 1))

    result = runner.invoke(app, ["--staged", "--format", "json"])

    assert result.exit_code == 1
    report = ReviewReport.model_validate_json(result.stdout)
    assert report.status == "failed"
    assert report.issue is not None and report.issue.code == "model_response_too_large"
    assert report.issue.code in result.stderr
    transport.assert_called_once()
