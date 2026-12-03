"""03-01 的状态契约可独立校验和往返序列化。"""

from uuid import uuid4

import pytest
from pydantic import ValidationError

from reviewguard.schemas.review import CommitSnapshot, ReviewRequest, ReviewSnapshot
from reviewguard.schemas.workflow import WorkflowBudget, WorkflowState


def test_version_and_snapshot_survive_a_state_update(
    workflow_request: ReviewRequest,
) -> None:
    start = WorkflowState(
        schema_version="1",
        run_id=uuid4().hex,
        repository_scope="repo-scope",
        request=workflow_request,
        model="offline-model",
        budget=WorkflowBudget(
            expires_at=2_000_000_000, max_input_bytes=32768, max_output_tokens=2048
        ),
    )
    snapshot = ReviewSnapshot(
        base_commit="a" * 40,
        head=CommitSnapshot(kind="commit", commit_id="b" * 40),
    )
    captured = start.model_copy(update={"snapshot": snapshot, "diff_digest": "c" * 64})
    updated = captured.model_copy(update={"model_steps": 1})
    restored = WorkflowState.model_validate_json(updated.model_dump_json())
    assert restored == updated
    assert restored.run_id == start.run_id
    assert restored.snapshot == snapshot
    with pytest.raises(ValidationError, match="schema_version"):
        WorkflowState.model_validate_json(
            restored.model_dump_json().replace(
                '"schema_version":"1"', '"schema_version":"0"', 1
            )
        )
