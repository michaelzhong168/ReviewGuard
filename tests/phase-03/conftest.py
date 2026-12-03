"""Phase 03 的固定 Git 输入与 SDK HTTP 替身。"""

from collections.abc import Callable
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest
from openai import DefaultAsyncHttpxClient

from reviewguard.schemas.review import CommitRange, ReviewRequest


@pytest.fixture
def workflow_request(
    repository_path: Path, git_command: Callable[..., bytes]
) -> ReviewRequest:
    (repository_path / "labels.txt").write_text("queued\n")
    git_command("add", "labels.txt")
    git_command("commit", "-qm", "Add shared label")
    (repository_path / "sample.txt").write_text("pending\n")
    git_command("commit", "-qam", "Change queued label")
    return ReviewRequest(
        repository_id=repository_path.name,
        source=CommitRange(kind="commits", base="HEAD^", head="HEAD"),
    )


@pytest.fixture
def workflow_transport(monkeypatch: pytest.MonkeyPatch) -> Mock:
    handle_request = Mock()

    def make_client(**kwargs: object) -> httpx.AsyncClient:
        return DefaultAsyncHttpxClient(
            transport=httpx.MockTransport(handle_request), **kwargs
        )

    monkeypatch.setenv("DASHSCOPE_API_KEY", "phase-three-secret")
    monkeypatch.setenv(
        "LLM_BASE_URL", "https://test.example.invalid/compatible-mode/v1"
    )
    monkeypatch.setattr(
        "reviewguard.models.bailian.DefaultAsyncHttpxClient", make_client
    )
    return handle_request
