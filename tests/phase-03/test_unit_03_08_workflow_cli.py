"""从正式 CLI 入口复跑固定样例并检查 v1.0 报告兼容性。"""

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from time import time
from unittest.mock import Mock
from uuid import uuid4

import httpx
import pytest
from typer.testing import CliRunner

from reviewguard.bootstrap import _workflow_dependencies, _workflow_scope
from reviewguard.cli.main import app
from reviewguard.persistence.workflow import open_workflow_checkpointer
from reviewguard.schemas.review import ReviewReport, ReviewRequest, ReviewStatus
from reviewguard.schemas.workflow import WorkflowBudget
from reviewguard.workflows.review import run_review_graph

_runner = CliRunner()
_RANGE = ["--base", "HEAD^", "--head", "HEAD", "--format", "json"]
_FINDING = {
    "title": "标签与判定值不一致",
    "description": "sample.txt 已更改为 pending，但 labels.txt 仍为 queued。",
    "severity": "P2",
    "location": {
        "path": "sample.txt",
        "side": "head",
        "start_line": 1,
        "end_line": 1,
    },
    "verification": "unverified",
}


def _model_reply(reason: str, message: dict) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [{"finish_reason": reason, "message": message}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
        },
    )


def _read_labels(count: int = 1) -> httpx.Response:
    return _model_reply(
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
                                "path": "labels.txt",
                                "start_line": 1,
                                "end_line": 1,
                            }
                        ),
                    },
                }
                for index in range(count)
            ],
        },
    )


def _cross_file(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    messages = body["messages"]
    assert body["model"] == "offline-model"
    if len(messages) == 2:
        assert "labels.txt" not in messages[-1]["content"]
        assert {definition["function"]["name"] for definition in body["tools"]} == {
            "get_diff",
            "read_file",
            "list_files",
            "search_code",
            "find_symbol",
        }
        return _read_labels()
    assert messages[-1]["tool_call_id"] == "read-0"
    header, line = map(
        json.loads, json.loads(messages[-1]["content"])["content"].splitlines()
    )
    assert header["path"] == "labels.txt"
    assert line == {"line": 1, "text": "queued\n"}
    return _model_reply("stop", {"content": json.dumps({"findings": [_FINDING]})})


@pytest.fixture(autouse=True)
def _cli_directory(repository_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(repository_path)
    monkeypatch.setenv("LLM_MODEL", "offline-model")


def test_three_modes_keep_report_contract(
    workflow_request: ReviewRequest,
    workflow_transport: Mock,
    transport: Mock,
) -> None:
    workflow_transport.side_effect = _cross_file
    transport.return_value = _model_reply("stop", {"content": '{"findings":[]}'})
    outcomes = []
    for mode in ("basic", "agent", "workflow"):
        result = _runner.invoke(app, [*_RANGE, "--mode", mode])
        assert result.exit_code == 0, result.output
        outcomes.append(ReviewReport.model_validate_json(result.stdout))

    basic, agent, workflow = outcomes
    assert {report.schema_version for report in outcomes} == {"1.0"}
    assert {report.status for report in outcomes} == {ReviewStatus.COMPLETED}
    assert all(report.snapshot == basic.snapshot for report in outcomes)
    assert basic.request == agent.request == workflow.request == workflow_request
    assert basic.findings == []
    assert workflow.findings == agent.findings
    assert workflow.exploration == agent.exploration
    assert workflow.coverage == agent.coverage
    assert workflow.usage == agent.usage
    assert workflow.exploration.evidence[0].location.path == "labels.txt"


def test_cli_resume_from_a_sqlite_node_boundary(
    repository_path: Path,
    workflow_request: ReviewRequest,
    workflow_transport: Mock,
) -> None:
    workflow_transport.side_effect = _cross_file
    run_id = uuid4().hex
    checkpoint = repository_path / "checkpoint.sqlite"

    async def start() -> None:
        async with open_workflow_checkpointer(checkpoint) as saver:
            paused = await run_review_graph(
                saver,
                _workflow_dependencies(repository_path, None),
                run_id=run_id,
                repository_scope=_workflow_scope(repository_path),
                request=workflow_request,
                model="offline-model",
                budget=WorkflowBudget(
                    expires_at=time() + 30,
                    max_input_bytes=32768,
                    max_output_tokens=2048,
                ),
                pause_before=("locate",),
            )
            assert paused.report is None

    asyncio.run(start())
    assert workflow_transport.call_count == 2
    env = dict(os.environ)
    env.pop("DASHSCOPE_API_KEY", None)
    env.pop("LLM_BASE_URL", None)
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "from reviewguard.cli.main import main; main()",
            "--checkpoint",
            str(checkpoint),
            "--resume",
            run_id,
            "--format",
            "json",
        ],
        cwd=repository_path,
        env=env,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr.decode()
    report = ReviewReport.model_validate_json(result.stdout)
    assert report.run_id == run_id
    assert report.status == ReviewStatus.COMPLETED
    assert report.findings[0].location.path == "sample.txt"
    assert report.exploration.evidence[0].location.path == "labels.txt"
    assert workflow_transport.call_count == 2
    assert b"phase-three-secret" not in checkpoint.read_bytes()


@pytest.mark.parametrize(
    ("result_type", "issue_code", "report_status", "calls"),
    [
        ("limited", "agent_tool_call_limit", ReviewStatus.PARTIAL, 1),
        ("invalid_output", "invalid_json", ReviewStatus.FAILED, 1),
        ("provider_failure", "model_request_failed", ReviewStatus.FAILED, 1),
        ("rate_limited", None, ReviewStatus.COMPLETED, 2),
    ],
)
def test_cli_routes_budget_and_model_failures(
    workflow_request: ReviewRequest,
    workflow_transport: Mock,
    result_type: str,
    issue_code: str | None,
    report_status: ReviewStatus,
    calls: int,
) -> None:
    match result_type:
        case "limited":
            workflow_transport.return_value = _read_labels(9)
        case "invalid_output":
            workflow_transport.return_value = _model_reply(
                "stop", {"content": "broken json"}
            )
        case "provider_failure":
            workflow_transport.return_value = httpx.Response(
                503, json={"error": {"message": "private-source-marker"}}
            )
        case "rate_limited":
            workflow_transport.side_effect = [
                httpx.Response(429, json={"error": {"message": "limit"}}),
                _model_reply("stop", {"content": '{"findings":[]}'}),
            ]
    result = _runner.invoke(app, [*_RANGE, "--mode", "workflow"])
    assert result.exit_code == int(issue_code is not None), result.output
    report = ReviewReport.model_validate_json(result.stdout)
    assert report.request == workflow_request
    assert report.status == report_status
    assert (report.issue.code if report.issue else None) == issue_code
    assert workflow_transport.call_count == calls
    assert "private-source-marker" not in result.output
    if result_type == "limited":
        assert report.exploration.tool_calls == 8
        assert len(report.exploration.evidence) == 8


def test_empty_diff_can_use_sqlite_without_model_configuration(
    repository_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    launcher = repository_path / "launcher"
    launcher.mkdir()
    monkeypatch.chdir(launcher)
    checkpoint = "checkpoint.sqlite"
    result = _runner.invoke(
        app,
        [
            "--repo",
            "..",
            "--staged",
            "--mode",
            "workflow",
            "--format",
            "json",
            "--checkpoint",
            checkpoint,
        ],
    )
    assert result.exit_code == 0, result.output
    report = ReviewReport.model_validate_json(result.stdout)
    assert report.status == ReviewStatus.EMPTY_DIFF
    assert report.run_id in result.stderr
    assert Path(checkpoint).is_file()
    resumed = _runner.invoke(
        app,
        [
            "--repo",
            str(repository_path),
            "--checkpoint",
            checkpoint,
            "--resume",
            report.run_id,
            "--format",
            "json",
        ],
    )
    assert resumed.exit_code == 0, resumed.output
    assert ReviewReport.model_validate_json(resumed.stdout) == report


def test_resume_missing_database_does_not_create_it(repository_path: Path) -> None:
    missing = repository_path / "does-not-exist.sqlite"
    result = _runner.invoke(
        app, ["--checkpoint", str(missing), "--resume", uuid4().hex]
    )
    assert result.exit_code == 1
    assert "找不到" in result.stderr
    assert not missing.exists()
