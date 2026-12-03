"""在固定 Git 样例上验收独立核查、预算、预览与 SQLite 恢复。"""

import asyncio
import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from time import time
from uuid import uuid4

import httpx
import pytest
from openai import DefaultAsyncHttpxClient
from typer.testing import CliRunner

from reviewguard.bootstrap import (
    _workflow_dependencies,
    _workflow_scope,
    run_workflow_review,
)
from reviewguard.cli.main import app
from reviewguard.integrations.github.preview import build_comment_preview
from reviewguard.persistence.workflow import open_workflow_checkpointer
from reviewguard.reporting.render import render_markdown
from reviewguard.schemas.review import CommitRange, ReviewReport, ReviewRequest
from reviewguard.schemas.workflow import WorkflowBudget
from reviewguard.workflows.review import run_review_graph


def _finding(
    title: str, severity: str = "P2", side: str = "head", line: int = 1
) -> dict:
    return {
        "title": title,
        "severity": severity,
        "description": title,
        "trigger": "加载状态配置",
        "impact": "显示错误的状态",
        "location": {
            "path": "sample.txt",
            "side": side,
            "start_line": line,
            "end_line": line,
        },
    }


class _OfflineModel:
    def __init__(self) -> None:
        self.findings = [
            _finding("删除了已使用的标签", "P0", "base"),
            _finding("新增标签为空", "P1"),
            _finding("同一标签用于外部调用"),
            _finding("另一个候选", "P3"),
            _finding("不存在的行", "P3", line=99),
        ]
        self.calls: list[str] = []
        self.replies = {
            "删除了已使用的标签": "confirmed",
            "新增标签为空": "rejected",
            "同一标签用于外部调用": "insufficient",
            "另一个候选": "bad_reference",
        }

    def respond(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        system, user = body["messages"]
        data = json.loads(user["content"])
        if "diff_lines" in data:
            self.calls.append("reviewer")
            assert body["tools"]
            reply = {"findings": self.findings}
        else:
            assert "tools" not in body
            assert "独立核查" in system["content"]
            candidate = data["candidate"]
            finding = candidate["finding"]
            self.calls.append(candidate["candidate_id"])
            evidence = data["evidence"][0]
            assert evidence["location"] == finding["location"]
            expected = (
                "queued\n" if finding["location"]["side"] == "base" else "pending\n"
            )
            assert evidence["snippet"] == expected
            verdict = self.replies[finding["title"]]
            if verdict == "provider_failure":
                return httpx.Response(
                    503, json={"error": {"message": "private-provider-detail"}}
                )
            reply = {
                "verdict": "confirmed" if verdict == "bad_reference" else verdict,
                "reason": "依据固定版本给出独立判断",
                "evidence_ids": [
                    "invented"
                    if verdict == "bad_reference"
                    else evidence["evidence_id"]
                ],
            }
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"finish_reason": "stop", "message": {"content": json.dumps(reply)}}
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 4,
                    "total_tokens": 14,
                },
            },
        )


@pytest.fixture
def sample(
    repository_path: Path,
    git_command: Callable[..., bytes],
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Path, ReviewRequest, _OfflineModel]:
    (repository_path / "sample.txt").write_text("queued\n")
    git_command("commit", "-qam", "Use queued label")
    (repository_path / "sample.txt").write_text("pending\n")
    git_command("commit", "-qam", "Change queued label")
    monkeypatch.chdir(repository_path)
    monkeypatch.setenv("DASHSCOPE_API_KEY", "phase-four-secret")
    monkeypatch.setenv(
        "LLM_BASE_URL", "https://test.example.invalid/compatible-mode/v1"
    )
    model = _OfflineModel()
    monkeypatch.setattr(
        "reviewguard.models.bailian.DefaultAsyncHttpxClient",
        lambda **kwargs: DefaultAsyncHttpxClient(
            transport=httpx.MockTransport(model.respond), **kwargs
        ),
    )
    request = ReviewRequest(
        repository_id=repository_path.name,
        source=CommitRange(kind="commits", base="HEAD^", head="HEAD"),
    )
    return repository_path, request, model


def test_cli_compare_agent_to_verified(
    sample: tuple[Path, ReviewRequest, _OfflineModel],
) -> None:
    _, _, model = sample
    runner = CliRunner()
    reports = {}
    for mode in ("agent", "verified"):
        result = runner.invoke(
            app,
            ["--base", "HEAD^", "--head", "HEAD", "--mode", mode, "--format", "json"],
        )
        assert result.exit_code == 1, result.output
        reports[mode] = ReviewReport.model_validate_json(result.stdout)
    single, verified = reports["agent"], reports["verified"]
    assert single.snapshot == verified.snapshot
    assert single.verification is None
    assert len(single.findings) == len(verified.findings) == 4
    details = verified.verification
    assert details is not None
    assert [item.verdict for item in details.results] == [
        "confirmed",
        "rejected",
        "insufficient",
        None,
        "insufficient",
    ]
    assert [item.status for item in details.results] == [
        "completed",
        "completed",
        "completed",
        "failed",
        "completed",
    ]
    assert details.results[3].reason == "invalid_verifier_output"
    assert details.results[0].candidate.finding.verification == "unverified"
    assert build_comment_preview(verified) == ()
    (preview,) = build_comment_preview(verified, enabled=True)
    assert preview.candidate_id == details.results[0].candidate.candidate_id
    assert preview.side == "LEFT"
    assert preview.line == 1
    assert verified.snapshot is not None
    assert details.results[0].evidence[0].snapshot_id == verified.snapshot.base_commit
    assert details.results[1].evidence[0].snapshot_id == preview.commit_id
    assert single.usage is not None and single.usage.total_tokens == 14
    assert details.usage is not None and details.usage.total_tokens == 56
    assert verified.usage is not None and verified.usage.total_tokens == 70
    assert model.calls == [
        "reviewer",
        "reviewer",
        "candidate-1",
        "candidate-2",
        "candidate-3",
        "candidate-4",
    ]
    assert r"invalid\_verifier\_output" in render_markdown(verified)


def test_budget_and_model_error_keep_later_outcomes(
    sample: tuple[Path, ReviewRequest, _OfflineModel],
) -> None:
    directory, request, model = sample
    model.findings.reverse()
    model.replies["删除了已使用的标签"] = "provider_failure"
    report = run_workflow_review(
        directory,
        request,
        model="offline",
        verify_findings=True,
        max_verification_candidates=2,
    )
    assert report.status == "partial"
    assert report.verification is not None
    results = report.verification.results
    assert results[0].status == "failed"
    assert results[0].reason == "model_request_failed"
    assert results[1].verdict == "rejected"
    assert results[2].status == "skipped"
    assert results[2].reason == "candidate_limit"
    assert "private-provider-detail" not in report.model_dump_json()
    assert model.calls == ["reviewer", "candidate-5", "candidate-4"]


def test_cancellation_preserves_completed_and_remaining_candidates(
    sample: tuple[Path, ReviewRequest, _OfflineModel],
) -> None:
    directory, request, model = sample
    report = run_workflow_review(
        directory,
        request,
        model="offline",
        verify_findings=True,
        is_cancelled=lambda: len(model.calls) >= 2,
    )
    assert report.status == "cancelled"
    assert report.verification is not None
    first, *remaining = report.verification.results
    assert first.verdict == "confirmed"
    assert all(
        result.status == "skipped" and result.reason == "cancelled"
        for result in remaining
    )


def test_sqlite_resume_does_not_resend_unknown_or_completed_calls(
    sample: tuple[Path, ReviewRequest, _OfflineModel],
) -> None:
    directory, request, model = sample
    checkpoint = directory / "verification.sqlite"
    run_id = uuid4().hex

    async def start() -> None:
        async with open_workflow_checkpointer(checkpoint) as saver:
            state = await run_review_graph(
                saver,
                _workflow_dependencies(directory, None),
                run_id=run_id,
                repository_scope=_workflow_scope(directory),
                request=request,
                model="offline",
                budget=WorkflowBudget(
                    expires_at=time() + 30,
                    max_input_bytes=32768,
                    max_output_tokens=2048,
                ),
                pause_before=("verify",),
                verify_findings=True,
            )
            assert state.verification_calls == 1
            assert state.report is None

    asyncio.run(start())
    assert model.calls == ["reviewer"]
    report = run_workflow_review(
        directory,
        None,
        model="offline",
        checkpoint_path=checkpoint,
        run_id=run_id,
    )
    assert report.verification is not None
    first, second, *_ = report.verification.results
    assert first.status == "failed"
    assert first.reason == "model_outcome_unknown"
    assert second.verdict == "rejected"
    assert model.calls == ["reviewer", "candidate-2", "candidate-3", "candidate-4"]
    assert (
        run_workflow_review(
            directory,
            None,
            model="offline",
            checkpoint_path=checkpoint,
            run_id=run_id,
        )
        == report
    )
    assert len(model.calls) == 4


def test_resume_reuses_completed_decision_mid_batch(
    sample: tuple[Path, ReviewRequest, _OfflineModel],
) -> None:
    directory, request, model = sample
    checkpoint = directory / "completed-decision.sqlite"
    run_id = uuid4().hex
    dependencies = _workflow_dependencies(directory, None)

    async def interrupt_second_verification(*args, **kwargs):
        if model.calls == ["reviewer", "candidate-1"]:
            raise RuntimeError("simulated interruption before next model response")
        return await dependencies.generate(*args, **kwargs)

    async def start() -> None:
        async with open_workflow_checkpointer(checkpoint) as saver:
            await run_review_graph(
                saver,
                replace(dependencies, generate=interrupt_second_verification),
                run_id=run_id,
                repository_scope=_workflow_scope(directory),
                request=request,
                model="offline",
                budget=WorkflowBudget(
                    expires_at=time() + 30,
                    max_input_bytes=32768,
                    max_output_tokens=2048,
                ),
                verify_findings=True,
            )

    with pytest.raises(RuntimeError, match="simulated interruption"):
        asyncio.run(start())
    report = run_workflow_review(
        directory,
        None,
        model="offline",
        checkpoint_path=checkpoint,
        run_id=run_id,
    )
    assert report.verification is not None
    first, second, third, *_ = report.verification.results
    assert first.verdict == "confirmed"
    assert second.reason == "model_outcome_unknown"
    assert third.verdict == "insufficient"
    assert model.calls == ["reviewer", "candidate-1", "candidate-3", "candidate-4"]


def test_missing_handoff_fields_keep_original_without_verifier_call(
    sample: tuple[Path, ReviewRequest, _OfflineModel],
) -> None:
    directory, request, model = sample
    model.findings = [_finding("缺少影响")]
    del model.findings[0]["impact"]
    report = run_workflow_review(
        directory, request, model="offline", verify_findings=True
    )
    assert report.verification is not None
    (result,) = report.verification.results
    assert result.candidate.finding.impact is None
    assert result.verdict == "insufficient"
    assert "触发条件或影响" in result.reason
    assert model.calls == ["reviewer"]


def test_mismatched_snapshot_read_cannot_confirm_candidate(
    sample: tuple[Path, ReviewRequest, _OfflineModel],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    directory, request, model = sample
    model.findings = [_finding("删除了已使用的标签", "P0", "base")]
    from reviewguard.tools.registry import ToolRegistry

    dispatch = ToolRegistry.dispatch

    async def incorrect_version(registry, call):
        result = await dispatch(registry, call)
        if call.name == "read_file":
            header, *lines = result.content.splitlines()
            source = json.loads(header)
            source["snapshot"]["commit_id"] = "a" * 40
            return replace(result, content="\n".join([json.dumps(source), *lines]))
        return result

    monkeypatch.setattr(ToolRegistry, "dispatch", incorrect_version)
    report = run_workflow_review(
        directory, request, model="offline", verify_findings=True
    )
    assert report.verification is not None
    (result,) = report.verification.results
    assert result.verdict == "insufficient"
    assert result.evidence == ()
    assert model.calls == ["reviewer"]
