"""从应用装配入口验证真实 Git 仓库的固定快照文件工具。"""

import asyncio
import json
from collections.abc import Callable
from pathlib import Path

import pytest

from reviewguard.bootstrap import build_review_tools
from reviewguard.schemas.model import ToolCall
from reviewguard.schemas.tool import ToolErrorCode, ToolResult
from reviewguard.tools.git import GitRepository
from reviewguard.tools.registry import ToolRegistry
from reviewguard.tools.snapshot_files import READ_FILES_PERMISSION


def _call(
    registry: ToolRegistry, name: str, side: str, **arguments: object
) -> ToolResult:
    return asyncio.run(
        registry.dispatch(ToolCall("sample", name, {"side": side, **arguments}))
    )


def _records(result: ToolResult) -> list[dict]:
    assert result.error is None and not result.truncated and result.content is not None
    return [json.loads(record) for record in result.content.splitlines()]


def test_commit_reads_follow_fixed_sides(
    repository_path: Path, git_command: Callable[..., bytes]
) -> None:
    file = repository_path / "版本.txt"
    file.write_bytes("旧版\r\n第二行".encode())
    git_command("add", "--", file.name)
    git_command("commit", "-m", "Base file")
    base = git_command("rev-parse", "HEAD").decode().strip()
    file.rename(repository_path / "renamed.txt")
    (repository_path / "renamed.txt").write_text("新版\n")
    git_command("add", "-A")
    git_command("commit", "-m", "Head file")
    diff = GitRepository(repository_path).capture_commits(base, "HEAD")
    (repository_path / "renamed.txt").write_text("捕获后\n")
    git_command("add", "-A")
    git_command("commit", "-m", "Move HEAD")
    registry = build_review_tools(diff, permissions=frozenset({READ_FILES_PERMISSION}))

    before = _records(_call(registry, "read_file", "base", path=file.name, end_line=1))
    assert before == [
        {
            "side": "base",
            "snapshot": {"commit_id": base},
            "path": file.name,
            "start_line": 1,
            "end_line": 1,
            "line_count": 2,
        },
        {"line": 1, "text": "旧版\r\n"},
    ]
    after = _records(_call(registry, "read_file", "head", path="renamed.txt"))
    assert after[0]["snapshot"] == {"commit_id": diff.head.commit_id}
    assert after[1] == {"line": 1, "text": "新版\n"}
    assert (
        _call(registry, "read_file", "head", path=file.name).error
        == ToolErrorCode.FILE_NOT_FOUND
    )
    assert {"path": "renamed.txt"} in _records(_call(registry, "list_files", "head"))


def test_local_snapshots_outlive_index_and_worktree_changes(
    repository_path: Path, git_command: Callable[..., bytes]
) -> None:
    path = repository_path / "sample.txt"
    path.write_text("committed\n")
    git_command("add", "--", path.name)
    git_command("commit", "-m", "Tracked file")
    path.write_text("index\n")
    git_command("add", "--", path.name)
    path.write_text("worktree")
    (repository_path / "untracked.txt").write_text("outside snapshot")
    repository = GitRepository(repository_path)
    staged = repository.capture_staged()
    unstaged = repository.capture_unstaged()
    path.write_text("later\n")
    git_command("add", "--", path.name)
    status = repository.status()
    index = (repository_path / ".git/index").read_bytes()
    permissions = frozenset({READ_FILES_PERMISSION})

    for diff, base, head in (
        (staged, "committed\n", "index\n"),
        (unstaged, "index\n", "worktree"),
    ):
        registry = build_review_tools(diff, permissions=permissions)
        for side, text in (("base", base), ("head", head)):
            records = _records(_call(registry, "read_file", side, path=path.name))
            assert records[1:] == [{"line": 1, "text": text}]
        head_list = _records(_call(registry, "list_files", "head"))
        assert head_list[0]["snapshot"] == {"tree_id": diff.head.tree_id}
        assert {"path": "untracked.txt"} not in head_list
        assert (
            _call(registry, "read_file", "head", path="untracked.txt").error
            == ToolErrorCode.FILE_NOT_FOUND
        )

    assert repository.status() == status
    assert (repository_path / ".git/index").read_bytes() == index
    assert path.read_text() == "later\n"


def test_file_tools_validate_paths_types_and_output_bounds(
    repository_path: Path, git_command: Callable[..., bytes]
) -> None:
    (repository_path / "symlink").symlink_to("../outside.txt")
    (repository_path / "binary").write_bytes(b"a\0b")
    (repository_path / "non-utf8").write_bytes(b"\xff")
    (repository_path / "empty").touch()
    (repository_path / "long").write_text("x" * 35_000)
    git_command("add", "-A")
    commit_id = git_command("rev-parse", "HEAD").decode().strip()
    git_command("update-index", "--add", "--cacheinfo", f"160000,{commit_id},submodule")
    diff = GitRepository(repository_path).capture_staged()
    restricted = build_review_tools(diff, permissions=frozenset())
    assert (
        _call(restricted, "read_file", "head", path="long").error
        == ToolErrorCode.PERMISSION_DENIED
    )
    assert (
        _call(restricted, "list_files", "head").error == ToolErrorCode.PERMISSION_DENIED
    )
    registry = build_review_tools(diff, permissions=frozenset({READ_FILES_PERMISSION}))
    assert [tool.name for tool in registry.definitions()] == ["list_files", "read_file"]
    for path in (
        "../outside.txt",
        "/etc/passwd",
        "nested/../long",
        ".git/config",
        "dir\\file",
    ):
        assert (
            _call(registry, "read_file", "head", path=path).error
            == ToolErrorCode.INVALID_ARGUMENTS
        )
    for path in ("binary", "non-utf8", "symlink", "submodule"):
        assert (
            _call(registry, "read_file", "head", path=path).error
            == ToolErrorCode.UNSUPPORTED_FILE
        )
    paths = _records(_call(registry, "list_files", "head"))[1:]
    assert {"path": "symlink"} not in paths
    assert {"path": "submodule"} not in paths
    assert (
        _call(registry, "read_file", "head", path="long", start_line=2).error
        == ToolErrorCode.LINE_RANGE_OUT_OF_BOUNDS
    )
    assert (
        _call(
            registry, "read_file", "head", path="long", start_line=2, end_line=1
        ).error
        == ToolErrorCode.INVALID_ARGUMENTS
    )
    assert (
        _records(_call(registry, "read_file", "head", path="empty"))[0]["line_count"]
        == 0
    )
    result = _call(registry, "read_file", "head", path="long")
    assert result.error is None and result.truncated and result.content is not None
    assert len(result.content.encode()) == 32 * 1024
    assert json.loads(result.content.splitlines()[0])["path"] == "long"


@pytest.mark.parametrize("tool", ["read_file", "list_files"])
def test_tool_arguments_cannot_select_another_snapshot(
    repository_path: Path, tool: str
) -> None:
    diff = GitRepository(repository_path).capture_commits("HEAD", "HEAD")
    registry = build_review_tools(diff, permissions=frozenset({READ_FILES_PERMISSION}))
    assert _call(registry, tool, "other").error == ToolErrorCode.INVALID_ARGUMENTS
    assert (
        _call(registry, tool, "head", ref="HEAD").error
        == ToolErrorCode.INVALID_ARGUMENTS
    )


def test_worktree_filter_exclusion_is_specific_to_captured_head(
    repository_path: Path, git_command: Callable[..., bytes]
) -> None:
    path = repository_path / "sample.txt"
    (repository_path / ".gitattributes").write_text("sample.txt filter=external\n")
    path.write_text("stored\n")
    git_command("add", "-A")
    git_command("commit", "-m", "Store filtered path")
    path.write_text("uncaptured\n")
    diff = GitRepository(repository_path).capture_unstaged()
    registry = build_review_tools(diff, permissions=frozenset({READ_FILES_PERMISSION}))

    assert _call(registry, "read_file", "head", path=path.name).error == (
        ToolErrorCode.UNSUPPORTED_FILE
    )
    assert {"path": path.name} not in _records(_call(registry, "list_files", "head"))
    assert _records(_call(registry, "read_file", "base", path=path.name))[1:] == [
        {"line": 1, "text": "stored\n"}
    ]


def test_oversized_blob_returns_stable_error(
    repository_path: Path, git_command: Callable[..., bytes]
) -> None:
    path = repository_path / "oversized.txt"
    path.write_bytes(b"x" * (8 * 1024 * 1024 + 1))
    git_command("add", "--", path.name)
    git_command("commit", "-m", "Store oversized blob")
    diff = GitRepository(repository_path).capture_commits("HEAD", "HEAD")
    registry = build_review_tools(diff, permissions=frozenset({READ_FILES_PERMISSION}))

    result = _call(registry, "read_file", "head", path=path.name)
    assert result == ToolResult("sample", "read_file", error=ToolErrorCode.OUTPUT_LIMIT)
