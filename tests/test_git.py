"""验证真实临时仓库上的只读 Git 接口和进程限制。"""

from collections.abc import Callable
from pathlib import Path
from unittest.mock import Mock

import pytest

from reviewguard.tools.git import (
    GitOutputLimitError,
    GitReferenceError,
    GitRepository,
    GitRepositoryError,
    GitTimeoutError,
)


def test_status_commit_and_diff_leave_repository_unchanged(
    repository_path: Path, git_command: Callable[..., bytes]
) -> None:
    path = repository_path
    (path / "sample.txt").write_text("after\n")
    git_command("add", "sample.txt")
    git_command("commit", "-qm", "update")
    (path / "sample.txt").write_text("local change\n")
    before = git_command("rev-parse", "HEAD")
    index = (path / ".git/index").read_bytes()

    repository = GitRepository(path)
    assert repository.root == path.resolve()
    assert repository.commit().encode() == before.strip()
    assert repository.status() == b" M sample.txt\0"
    assert repository.diff("HEAD", "HEAD") == b""
    assert b"+after\n" in repository.diff("HEAD^", "HEAD")
    assert git_command("rev-parse", "HEAD") == before
    assert (path / ".git/index").read_bytes() == index
    assert (path / "sample.txt").read_text() == "local change\n"


def test_missing_repository_and_invalid_reference(
    repository_path: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    with pytest.raises(GitRepositoryError):
        GitRepository(tmp_path_factory.mktemp("outside"))
    repository = GitRepository(repository_path)
    assert repository.status() == b""
    with pytest.raises(GitReferenceError):
        repository.commit("missing-ref")


def test_status_output_is_bounded(repository_path: Path) -> None:
    repository = GitRepository(repository_path, max_output_bytes=512)
    for number in range(60):
        (repository_path / f"untracked-{number}.txt").touch()
    with pytest.raises(GitOutputLimitError):
        repository.status()


def test_git_process_times_out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    command = tmp_path / "git"
    command.write_text("#!/bin/sh\nexec /bin/sleep 5\n")
    command.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(GitTimeoutError):
        GitRepository(tmp_path, timeout_seconds=0.1)


def test_total_git_budget_refuses_new_subprocess_after_expiry(
    repository_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = Mock(return_value=10.0)
    monkeypatch.setattr("reviewguard.tools.git.monotonic", clock)
    repository = GitRepository(repository_path, total_timeout_seconds=1)

    clock.return_value = 11.0
    spawn = Mock()
    monkeypatch.setattr("reviewguard.tools.git.subprocess.Popen", spawn)

    with pytest.raises(GitTimeoutError, match="已到期"):
        repository.capture_staged()
    spawn.assert_not_called()
