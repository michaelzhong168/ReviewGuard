"""03-02～03-07 的节点、SQLite 恢复、运行隔离和故障收敛。"""

import asyncio
import json
import logging
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from time import time
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest

from reviewguard.bootstrap import _workflow_dependencies, _workflow_scope
from reviewguard.persistence.workflow import (
    WorkflowStorageError,
    open_workflow_checkpointer,
)
from reviewguard.review.single import ReviewStageError
from reviewguard.schemas.model import AssistantMessage, ModelTurn, TokenUsage, ToolCall
from reviewguard.schemas.review import ReviewRequest, ReviewStatus, StagedChanges
from reviewguard.schemas.workflow import WorkflowBudget
from reviewguard.workflows.review import WorkflowError, run_review_graph


def _params(directory: Path, request: ReviewRequest) -> dict:
    return {
        "run_id": uuid4().hex,
        "repository_scope": _workflow_scope(directory),
        "request": request,
        "model": "original-model",
        "budget": WorkflowBudget(
            expires_at=time() + 30, max_input_bytes=32768, max_output_tokens=2048
        ),
    }


def _done() -> ModelTurn:
    return ModelTurn(AssistantMessage('{"findings":[]}'), "stop", TokenUsage(10, 4, 14))


def test_sqlite_reopens_from_tool_and_keeps_original_commit(
    repository_path: Path,
    git_command: Callable[..., bytes],
    workflow_request: ReviewRequest,
    caplog: pytest.LogCaptureFixture,
) -> None:
    params = _params(repository_path, workflow_request)
    db = repository_path / "checkpoints.sqlite"
    call = ToolCall(
        "read-1",
        "read_file",
        {"side": "head", "path": "labels.txt", "start_line": 1, "end_line": 1},
    )
    generate = AsyncMock(
        side_effect=[
            ModelTurn(
                AssistantMessage(None, (call,)), "tool_calls", TokenUsage(10, 4, 14)
            ),
            _done(),
        ]
    )
    deps = replace(_workflow_dependencies(repository_path, None), generate=generate)
    caplog.set_level(logging.INFO, logger="reviewguard.workflows.review")

    async def start():
        async with open_workflow_checkpointer(db) as saver:
            return await run_review_graph(saver, deps, **params, pause_before=("tool",))

    async def resume(**changes: object):
        async with open_workflow_checkpointer(db, existing=True) as saver:
            return await run_review_graph(
                saver, deps, **(params | {"request": None} | changes)
            )

    paused = asyncio.run(start())
    assert paused.report is None
    assert [entry.node for entry in paused.events] == [
        "prepare",
        "reserve_model",
        "model",
    ]
    assert generate.await_count == 1
    assert paused.tool_calls == 0
    (repository_path / "labels.txt").write_text("different live label\n")
    git_command("commit", "-qam", "Move HEAD")
    recovered = asyncio.run(resume(model="different-model"))
    assert recovered.snapshot == paused.snapshot
    assert recovered.run_id == paused.run_id
    assert recovered.budget == paused.budget
    assert recovered.report is not None
    assert recovered.report.status == ReviewStatus.COMPLETED
    assert recovered.report.usage.total_tokens == 28
    assert recovered.report.exploration.evidence[0].location.path == "labels.txt"
    history, _, model, output_tokens, _ = generate.await_args.args
    assert model == "original-model"
    assert output_tokens == 2048
    assert "queued" in history.messages[-1].result.content
    assert "different live label" not in history.messages[-1].result.content
    assert recovered.events[: len(paused.events)] == paused.events
    assert recovered.tool_calls == 1
    assert db.stat().st_mode & 0o777 == 0o600

    with pytest.raises(WorkflowError, match="仓库不匹配"):
        asyncio.run(resume(repository_scope="another-repo"))
    with pytest.raises(WorkflowError, match="找不到"):
        asyncio.run(resume(run_id=uuid4().hex))
    assert asyncio.run(resume()).report == recovered.report
    assert generate.await_count == 2
    events = [record for record in caplog.records if hasattr(record, "workflow_event")]
    assert any(
        record.workflow_event == "resume" and record.next_node == "tool"
        for record in events
    )
    assert events[-1].workflow_event == "report"
    assert events[-1].token_usage["total_tokens"] == 28
    assert {record.review_run_id for record in events} == {paused.run_id}
    assert all(
        "queued" not in str(record.__dict__)
        and "phase-three-secret" not in str(record.__dict__)
        for record in events
    )


@pytest.mark.parametrize("change_snapshot", [False, True])
def test_staged_resume_requires_the_original_tree(
    repository_path: Path,
    git_command: Callable[..., bytes],
    change_snapshot: bool,
) -> None:
    target = repository_path / "sample.txt"
    target.write_text("original staged content\n")
    git_command("add", "sample.txt")
    params = _params(
        repository_path,
        ReviewRequest(
            repository_id=repository_path.name, source=StagedChanges(kind="staged")
        ),
    )
    db = repository_path / "checkpoints.sqlite"
    generate = AsyncMock(return_value=_done())
    deps = replace(_workflow_dependencies(repository_path, None), generate=generate)

    async def start_and_resume() -> None:
        async with open_workflow_checkpointer(db) as saver:
            paused = await run_review_graph(
                saver, deps, **params, pause_before=("reserve_model",)
            )
        target.write_text("edited working tree\n")
        if change_snapshot:
            git_command("add", "sample.txt")
        async with open_workflow_checkpointer(db, existing=True) as saver:
            if change_snapshot:
                with pytest.raises(WorkflowError, match="快照已失效"):
                    await run_review_graph(saver, deps, **(params | {"request": None}))
                generate.assert_not_awaited()
            else:
                recovered = await run_review_graph(
                    saver, deps, **(params | {"request": None})
                )
                assert recovered.report is not None
                assert recovered.report.snapshot == paused.snapshot
                assert recovered.report.status == ReviewStatus.COMPLETED
                assert (
                    "original staged content"
                    in generate.await_args.args[0].messages[1].content
                )

    asyncio.run(start_and_resume())


def test_cancel_during_model_preserves_unknown_outcome(
    repository_path: Path, workflow_request: ReviewRequest
) -> None:
    params = _params(repository_path, workflow_request)
    db = repository_path / "checkpoints.sqlite"

    async def exercise() -> None:
        started = asyncio.Event()

        async def blocked_model(*args: object) -> ModelTurn:
            started.set()
            await asyncio.Future()
            raise AssertionError

        deps = replace(
            _workflow_dependencies(repository_path, None), generate=blocked_model
        )
        async with open_workflow_checkpointer(db) as saver:
            running = asyncio.create_task(run_review_graph(saver, deps, **params))
            await asyncio.wait_for(started.wait(), 8)
            running.cancel()
            with pytest.raises(asyncio.CancelledError):
                await running

        replacement = AsyncMock(return_value=_done())
        deps = replace(deps, generate=replacement)
        async with open_workflow_checkpointer(db, existing=True) as saver:
            resumed = await run_review_graph(
                saver, deps, **(params | {"request": None})
            )
        replacement.assert_not_awaited()
        assert resumed.report.status == ReviewStatus.FAILED
        assert resumed.report.issue.code == "model_outcome_unknown"
        assert resumed.model_steps == 1

    asyncio.run(exercise())


def test_sqlite_rejects_damage_and_concurrent_use(repository_path: Path) -> None:
    db = repository_path / "checkpoints.sqlite"
    other = repository_path / "corrupt.sqlite"
    other.write_text("not a database")
    other.chmod(0o600)

    async def exercise() -> None:
        async with open_workflow_checkpointer(db):
            with pytest.raises(WorkflowStorageError, match="另一个运行"):
                async with open_workflow_checkpointer(db):
                    pytest.fail("the same local database was opened twice")
        async with open_workflow_checkpointer(other) as saver:
            await saver.aget_tuple({"configurable": {"thread_id": uuid4().hex}})

    with pytest.raises(WorkflowStorageError, match="无法读写"):
        asyncio.run(exercise())


@pytest.mark.parametrize(
    ("failure", "attempts", "status", "code"),
    [
        ("model_rate_limited", 2, ReviewStatus.FAILED, "model_rate_limited"),
        (
            "model_configuration_invalid",
            1,
            ReviewStatus.FAILED,
            "model_configuration_invalid",
        ),
        ("model_request_failed", 1, ReviewStatus.FAILED, "model_request_failed"),
        ("temporary_once", 2, ReviewStatus.COMPLETED, None),
    ],
)
def test_only_explicit_rejection_is_retried(
    repository_path: Path,
    workflow_request: ReviewRequest,
    failure: str,
    attempts: int,
    status: ReviewStatus,
    code: str | None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    params = _params(repository_path, workflow_request)
    error = ReviewStageError(
        "model_rate_limited" if failure == "temporary_once" else failure, "公开错误"
    )
    generate = AsyncMock(
        side_effect=[error, _done()] if failure == "temporary_once" else error
    )
    caplog.set_level(logging.INFO, logger="reviewguard.workflows.review")

    async def exercise():
        async with open_workflow_checkpointer(None) as saver:
            return await run_review_graph(
                saver,
                replace(
                    _workflow_dependencies(repository_path, None), generate=generate
                ),
                **params,
            )

    state = asyncio.run(exercise())
    assert state.report.status == status
    assert (state.report.issue.code if state.report.issue else None) == code
    assert generate.await_count == state.model_steps == attempts
    assert state.events[-1].node == "report"
    assert state.events[-1].status == status
    assert state.events[-1].issue_code == code
    logged = [record for record in caplog.records if hasattr(record, "workflow_event")]
    assert logged[-1].review_run_id == state.run_id
    assert logged[-1].status == status


def test_model_deadline_cancels_request_without_retry(
    repository_path: Path,
    workflow_request: ReviewRequest,
) -> None:
    params = _params(repository_path, workflow_request)
    # 真实 asyncio.timeout 负责取消挂起的请求。
    stopped = Mock()

    async def generate(*args: object) -> ModelTurn:
        try:
            await asyncio.Future()
        finally:
            stopped()
        raise AssertionError

    async def exercise():
        async with open_workflow_checkpointer(None) as saver:
            return await run_review_graph(
                saver,
                replace(
                    _workflow_dependencies(repository_path, None), generate=generate
                ),
                **(
                    params
                    | {
                        "budget": params["budget"].model_copy(
                            update={"expires_at": time() + 1}
                        )
                    }
                ),
            )

    state = asyncio.run(exercise())
    stopped.assert_called_once()
    assert state.report.status == ReviewStatus.PARTIAL
    assert state.report.issue.code == "agent_timeout"
    assert state.model_steps == 1


def test_incompatible_checkpoint_version_is_rejected(
    repository_path: Path, workflow_request: ReviewRequest
) -> None:
    params = _params(repository_path, workflow_request)
    deps = _workflow_dependencies(repository_path, None)

    async def exercise() -> None:
        async with open_workflow_checkpointer(None) as saver:
            paused = await run_review_graph(
                saver, deps, **params, pause_before=("reserve_model",)
            )
            config = {"configurable": {"thread_id": paused.run_id}}
            stored = await saver.aget_tuple(config)
            values = stored.checkpoint["channel_values"]
            obsolete = json.loads(values["state"])
            obsolete["schema_version"] = "0"
            values["state"] = json.dumps(obsolete)
            await saver.aput(
                stored.parent_config,
                stored.checkpoint,
                stored.metadata,
                {"state": stored.checkpoint["channel_versions"]["state"]},
            )
            with pytest.raises(WorkflowError, match="状态版本不受支持"):
                await run_review_graph(saver, deps, **(params | {"request": None}))

    asyncio.run(exercise())


def test_model_write_is_used_when_next_checkpoint_was_not_committed(
    repository_path: Path,
    workflow_request: ReviewRequest,
) -> None:
    params = _params(repository_path, workflow_request)
    generate = AsyncMock(return_value=_done())
    deps = replace(_workflow_dependencies(repository_path, None), generate=generate)
    db = repository_path / "checkpoints.sqlite"

    async def exercise() -> None:
        async with open_workflow_checkpointer(db) as saver:
            paused = await run_review_graph(
                saver, deps, **params, pause_before=("locate",)
            )
            latest = await saver.aget_tuple(
                {"configurable": {"thread_id": paused.run_id}}
            )
            # 保留节点的中间写入，模拟进程在下一步完整检查点提交前中断。
            await saver.conn.execute(
                "DELETE FROM checkpoints WHERE thread_id = ? AND checkpoint_id = ?",
                (paused.run_id, latest.checkpoint["id"]),
            )
            await saver.conn.commit()
        async with open_workflow_checkpointer(db, existing=True) as saver:
            resumed = await run_review_graph(
                saver, deps, **(params | {"request": None})
            )
        assert resumed.report.status == ReviewStatus.COMPLETED
        assert resumed.report.usage.total_tokens == 14
        assert [event.node for event in resumed.events].count("model") == 1

    asyncio.run(exercise())
    generate.assert_awaited_once()
