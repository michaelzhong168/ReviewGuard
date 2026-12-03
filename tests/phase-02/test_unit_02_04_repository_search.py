"""用真实 Git 与 Ripgrep 验证固定快照查询。"""

import asyncio
import json
import shutil
import signal
from collections.abc import Callable
from pathlib import Path

import pytest

from reviewguard.bootstrap import build_review_tools
from reviewguard.schemas.model import ToolCall
from reviewguard.schemas.tool import ToolErrorCode, ToolResult
from reviewguard.tools import snapshot_search
from reviewguard.tools.git import GitRepository
from reviewguard.tools.registry import ToolRegistry
from reviewguard.tools.snapshot_search import READ_HISTORY_PERMISSION, SEARCH_PERMISSION


def _call(registry: ToolRegistry, tool: str, **args: object) -> ToolResult:
    return asyncio.run(registry.dispatch(ToolCall("lookup", tool, args)))


def _records(result: ToolResult) -> list[dict]:
    assert result.error is None and result.content is not None and not result.truncated
    return [json.loads(line) for line in result.content.splitlines()]


@pytest.fixture
def lookup_registry(
    repository_path: Path,
    git_command: Callable[..., bytes],
    monkeypatch: pytest.MonkeyPatch,
) -> ToolRegistry:
    """固定一批暂存文件，随后修改实时索引与工作区。"""
    monkeypatch.setenv("RIPGREP_CONFIG_PATH", str(repository_path / "rg.config"))
    (repository_path / "rg.config").write_text("--invert-match\n")
    path = repository_path / "nested"
    path.mkdir()
    (path / "second.txt").write_text("needle\nneedles\n")
    (repository_path / "first.txt").write_text("before\nneedle\nneedle.*\n")
    (repository_path / "binary").write_bytes(b"needle\x00")
    (repository_path / "invalid").write_bytes(b"needle\xff")
    (repository_path / "outside").symlink_to("../outside.txt")
    (repository_path.parent / "outside.txt").write_text("needle\n")
    git_command("add", "--", "nested", "first.txt", "binary", "invalid", "outside")
    diff = GitRepository(repository_path).capture_staged()
    (repository_path / "first.txt").write_text("live-only\n")
    (repository_path / "untracked.txt").write_text("needle\n")
    git_command("add", "--", "first.txt")
    return build_review_tools(diff, permissions=frozenset({SEARCH_PERMISSION}))


def test_text_search_returns_sorted_fixed_matches(
    lookup_registry: ToolRegistry,
) -> None:
    records = _records(
        _call(lookup_registry, "search_code", side="head", query="needle")
    )
    assert len(records[0]["snapshot"]["tree_id"]) == 40
    assert records[0]["side"] == "head" and records[0]["has_more"] is False
    assert records[1:] == [
        {"path": "first.txt", "line": 2, "text": "needle\n"},
        {"path": "first.txt", "line": 3, "text": "needle.*\n"},
        {"path": "nested/second.txt", "line": 1, "text": "needle\n"},
        {"path": "nested/second.txt", "line": 2, "text": "needles\n"},
    ]
    for query in ("live-only", "--help", "Needle"):
        empty = _records(
            _call(lookup_registry, "search_code", side="head", query=query)
        )
        assert len(empty) == 1 and empty[0]["has_more"] is False
    literal = _records(_call(lookup_registry, "search_code", side="head", query=".*"))
    assert literal[1:] == [{"path": "first.txt", "line": 3, "text": "needle.*\n"}]
    assert (
        len(
            _records(_call(lookup_registry, "search_code", side="base", query="needle"))
        )
        == 1
    )


def test_symbol_scope_and_match_limit(lookup_registry: ToolRegistry) -> None:
    scoped = _records(
        _call(
            lookup_registry, "find_symbol", side="head", symbol="needle", path="nested"
        )
    )
    assert scoped[1:] == [{"path": "nested/second.txt", "line": 1, "text": "needle\n"}]
    limited = _records(
        _call(lookup_registry, "find_symbol", side="head", symbol="needle", limit=1)
    )
    assert limited[0]["has_more"] and len(limited) == 2
    assert (
        _call(
            lookup_registry,
            "search_code",
            side="head",
            query="needle",
            path="../outside.txt",
        ).error
        == ToolErrorCode.INVALID_ARGUMENTS
    )
    assert (
        _call(
            lookup_registry, "search_code", side="head", query="needle", ref="HEAD"
        ).error
        == ToolErrorCode.INVALID_ARGUMENTS
    )
    assert (
        _call(lookup_registry, "get_git_history").error
        == ToolErrorCode.PERMISSION_DENIED
    )


def test_search_limits_input_and_output(
    repository_path: Path,
    git_command: Callable[..., bytes],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (repository_path / "large.txt").write_text("match " + "x" * 35_000)
    git_command("add", "large.txt")
    diff = GitRepository(repository_path).capture_staged()
    registry = build_review_tools(diff, permissions=frozenset({SEARCH_PERMISSION}))
    result = _call(registry, "search_code", side="head", query="match")
    assert result.error is None and result.truncated and result.content is not None
    assert len(result.content.encode()) == 32 * 1024

    monkeypatch.setattr(snapshot_search, "_MAX_SEARCH_BYTES", 32)
    assert (
        _call(registry, "search_code", side="head", query="match").error
        == ToolErrorCode.OUTPUT_LIMIT
    )


def test_real_ripgrep_timeout_reaps_child(
    repository_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spawn = asyncio.create_subprocess_exec
    children = []

    async def wait_for_input(
        *args: str, **kwargs: object
    ) -> asyncio.subprocess.Process:
        kwargs["stdin"] = asyncio.subprocess.PIPE
        process = await spawn(*args[:-1], "-", **kwargs)
        children.append(process)
        return process

    monkeypatch.setattr(asyncio, "create_subprocess_exec", wait_for_input)
    # 缩短注册表超时，保留真实 Git 快照读取和 Ripgrep 子进程。
    monkeypatch.setattr(snapshot_search, "_TIMEOUT_SECONDS", 0.5)
    diff = GitRepository(repository_path).capture_commits("HEAD", "HEAD")
    registry = build_review_tools(diff, permissions=frozenset({SEARCH_PERMISSION}))
    result = _call(registry, "search_code", side="head", query="needle")
    assert result.error == ToolErrorCode.TIMEOUT
    assert [process.returncode for process in children] == [-signal.SIGKILL]


def test_history_is_pinned_to_range_and_local_head(
    repository_path: Path, git_command: Callable[..., bytes]
) -> None:
    repository = GitRepository(repository_path)
    base = repository.commit()
    for path, subject in (("first.txt", "First"), ("second.txt", "Second")):
        (repository_path / path).write_text(subject)
        git_command("add", path)
        git_command("commit", "-qm", subject)
    head = repository.commit()
    histories = [
        repository.capture_commits(base, head),
        repository.capture_staged(),
        repository.capture_unstaged(),
    ]
    git_command("commit", "--allow-empty", "-qm", "After capture")

    for index, diff in enumerate(histories):
        registry = build_review_tools(
            diff, permissions=frozenset({READ_HISTORY_PERMISSION})
        )
        result = _records(_call(registry, "get_git_history"))
        assert result[0] == {
            "head": {"commit_id": head},
            "base": {"commit_id": base} if index == 0 else None,
            "has_more": False,
        }
        assert [entry["subject"] for entry in result[1:]] == (
            ["Second", "First"] if index == 0 else ["Second", "First", "initial"]
        )
        limited = _records(_call(registry, "get_git_history", limit=1))
        assert limited[0]["has_more"] and limited[1]["commit_id"] == head
        assert [
            entry["subject"]
            for entry in _records(_call(registry, "get_git_history", path="first.txt"))[
                1:
            ]
        ] == ["First"]
        assert len(_records(_call(registry, "get_git_history", path="*.txt"))) == 1
        assert (
            _call(registry, "search_code", side="head", query="First").error
            == ToolErrorCode.PERMISSION_DENIED
        )


def test_unstaged_search_uses_captured_blob(repository_path: Path) -> None:
    path = repository_path / "sample.txt"
    path.write_text("captured_name\n")
    diff = GitRepository(repository_path).capture_unstaged()
    path.write_text("live_name\n")
    registry = build_review_tools(diff, permissions=frozenset({SEARCH_PERMISSION}))
    records = _records(
        _call(registry, "find_symbol", side="head", symbol="captured_name")
    )
    assert records[1:] == [{"path": "sample.txt", "line": 1, "text": "captured_name\n"}]


def test_missing_ripgrep_reports_dependency_error(
    lookup_registry: ToolRegistry, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    git = shutil.which("git")
    assert git is not None
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "git").symlink_to(git)
    monkeypatch.setenv("PATH", str(bin_dir))
    assert _call(lookup_registry, "search_code", side="head", query="needle").error == (
        ToolErrorCode.DEPENDENCY_UNAVAILABLE
    )
