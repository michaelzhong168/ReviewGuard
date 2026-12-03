"""v0.2 离线回归。通过 CLI 比较同一对提交的两种审查方式。"""

import json
from collections.abc import Callable
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest
from openai import DefaultAsyncHttpxClient
from typer.testing import CliRunner

from reviewguard.cli.main import app
from reviewguard.schemas.review import ReviewReport

runner = CliRunner()
USAGE = {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14}


@pytest.fixture
def cross_file(
    repository_path: Path,
    git_command: Callable[..., bytes],
    monkeypatch: pytest.MonkeyPatch,
) -> list[str]:
    (repository_path / "labels.py").write_text(
        'def is_queued(label):\n    return label == "queued"\n'
    )
    change = repository_path / "tasks.py"
    before = (
        "from labels import is_queued\n\n"
        'def label_for_new_task():\n    return "queued"\n\n'
        "def should_enqueue():\n    return is_queued(label_for_new_task())\n"
    )
    change.write_text(before)
    git_command("add", "labels.py", "tasks.py")
    git_command("commit", "-qm", "Queue uses a shared label")
    base = git_command("rev-parse", "HEAD").decode().strip()
    change.write_text(before.replace('"queued"', '"pending"'))
    git_command("commit", "-qam", "Rename the queue label")
    head = git_command("rev-parse", "HEAD").decode().strip()
    # 提交后修改关联文件，验证工具仍读取目标提交。
    (repository_path / "labels.py").write_text('WORKTREE_ONLY = "pending"\n')
    monkeypatch.chdir(repository_path)
    monkeypatch.setenv("DASHSCOPE_API_KEY", "synthetic-key")
    monkeypatch.setenv(
        "LLM_BASE_URL", "https://test.example.invalid/compatible-mode/v1"
    )
    monkeypatch.setenv("LLM_MODEL", "offline-model")
    return ["--base", base, "--head", head]


@pytest.fixture
def async_transport(monkeypatch: pytest.MonkeyPatch) -> Mock:
    handler = Mock()

    def client(**kwargs: object) -> httpx.AsyncClient:
        return DefaultAsyncHttpxClient(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr("reviewguard.models.bailian.DefaultAsyncHttpxClient", client)
    return handler


def _response(reason: str, message: dict) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [{"finish_reason": reason, "message": message}],
            "usage": USAGE,
        },
    )


def _read_labels(count: int = 1, *, path: str = "labels.py") -> httpx.Response:
    return _response(
        "tool_calls",
        {
            "content": None,
            "tool_calls": [
                {
                    "id": f"read-{index}",
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "arguments": json.dumps(
                            {
                                "side": "head",
                                "path": path,
                                "start_line": 2,
                                "end_line": 2,
                            }
                        ),
                    },
                }
                for index in range(count)
            ],
        },
    )


def test_cross_file_modes_repeat(
    cross_file: list[str], transport: Mock, async_transport: Mock
) -> None:
    finding = {
        "title": "新任务无法进入待处理队列",
        "description": "tasks.py 返回 pending，而 head labels.py:2 仍只接受 queued。",
        "severity": "P2",
        "location": {
            "path": "tasks.py",
            "side": "head",
            "start_line": 4,
            "end_line": 4,
        },
        "verification": "unverified",
    }

    def respond(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert payload["max_tokens"] == 2048
        assert {tool["function"]["name"] for tool in payload["tools"]} == {
            "get_diff",
            "read_file",
            "list_files",
            "search_code",
            "find_symbol",
        }
        messages = payload["messages"]
        if len(messages) == 2:
            assert "labels.py" not in messages[-1]["content"]
            return _read_labels()
        assert messages[-1]["tool_call_id"] == "read-0"
        header, line = map(
            json.loads, json.loads(messages[-1]["content"])["content"].splitlines()
        )
        assert header["snapshot"] == {"commit_id": cross_file[-1]}
        assert header["path"] == "labels.py"
        assert line == {"line": 2, "text": '    return label == "queued"\n'}
        return _response("stop", {"content": json.dumps({"findings": [finding]})})

    async_transport.side_effect = respond
    transport.side_effect = lambda _: _response("stop", {"content": '{"findings":[]}'})
    for _ in range(2):
        basic = runner.invoke(app, [*cross_file, "--mode", "basic", "--format", "json"])
        agent = runner.invoke(app, [*cross_file, "--mode", "agent", "--format", "json"])
        assert basic.exit_code == agent.exit_code == 0, agent.output
        before, after = (
            ReviewReport.model_validate_json(result.stdout) for result in (basic, agent)
        )
        assert before.snapshot == after.snapshot
        assert before.status == after.status == "completed"
        assert not before.findings and before.exploration is None
        assert [item.model_dump(mode="json") for item in after.findings] == [finding]
        assert after.coverage is not None
        assert after.coverage.included_files == after.coverage.total_files == 1
        assert after.exploration is not None
        assert after.exploration.stop_reason == "completed"
        assert after.exploration.model_steps == 2
        assert after.exploration.tool_calls == 1
        assert after.usage is not None and after.usage.total_tokens == 28
        (evidence,) = after.exploration.evidence
        assert evidence.tool == "read_file"
        assert evidence.location.model_dump(mode="json") == {
            "path": "labels.py",
            "side": "head",
            "start_line": 2,
            "end_line": 2,
        }
        assert "return label ==" not in agent.stdout
    assert transport.call_count == 2
    assert async_transport.call_count == 4


def test_tool_limit_retains_evidence_and_coverage(
    cross_file: list[str], async_transport: Mock
) -> None:
    async_transport.return_value = _read_labels(9)
    args = [*cross_file, "--mode", "agent"]
    result = runner.invoke(app, [*args, "--format", "json"])
    assert result.exit_code == 1, result.output
    report = ReviewReport.model_validate_json(result.stdout)
    assert report.status == "partial"
    assert report.issue is not None and report.issue.code == "agent_tool_call_limit"
    assert report.coverage is not None and report.coverage.included_files == 1
    assert report.exploration is not None
    assert report.exploration.tool_calls == 8
    assert len(report.exploration.evidence) == 8
    assert report.findings == []
    async_transport.assert_called_once()
    markdown = runner.invoke(app, [*args, "--format", "markdown"])
    assert markdown.exit_code == 1, markdown.output
    assert "100.0%" in markdown.stdout and "tool_call_limit" in markdown.stdout


def test_tool_error_does_not_appear_as_success(
    cross_file: list[str], async_transport: Mock
) -> None:
    async_transport.side_effect = [
        _read_labels(path="../labels.py"),
        _response("stop", {"content": '{"findings":[]}'}),
    ]
    result = runner.invoke(app, [*cross_file, "--mode", "agent", "--format", "json"])
    assert result.exit_code == 1, result.output
    report = ReviewReport.model_validate_json(result.stdout)
    assert report.status == "partial"
    assert report.issue is not None and report.issue.code == "tool_results_limited"
    assert report.exploration is not None
    assert report.exploration.tool_errors == 1
    assert not report.exploration.evidence


def test_agent_empty_diff_skips_model(
    cross_file: list[str], monkeypatch: pytest.MonkeyPatch, async_transport: Mock
) -> None:
    monkeypatch.delenv("DASHSCOPE_API_KEY")
    result = runner.invoke(
        app,
        [
            *cross_file[:2],
            "--head",
            cross_file[1],
            "--mode",
            "agent",
            "--format",
            "json",
        ],
    )
    assert result.exit_code == 0, result.output
    assert ReviewReport.model_validate_json(result.stdout).status == "empty_diff"
    async_transport.assert_not_called()


@pytest.mark.parametrize("mode", ["basic", "agent"])
def test_partial_diff_has_coverage_without_a_model_call(
    mode: str,
    cross_file: list[str],
    repository_path: Path,
    git_command: Callable[..., bytes],
    transport: Mock,
    async_transport: Mock,
) -> None:
    (repository_path / "data.bin").write_bytes(b"\x00\x01")
    git_command("add", "data.bin")
    result = runner.invoke(app, ["--staged", "--mode", mode, "--format", "json"])
    assert result.exit_code == 1, result.output
    report = ReviewReport.model_validate_json(result.stdout)
    assert report.status == "partial"
    assert report.issue is not None and report.issue.code == "no_reviewable_changes"
    assert report.coverage is not None
    assert report.coverage.included_files == 0 and report.coverage.total_files == 1
    transport.assert_not_called()
    async_transport.assert_not_called()
