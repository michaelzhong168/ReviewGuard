"""在当前审查快照中查找文本、符号和提交。"""

import asyncio
import json
from collections.abc import AsyncGenerator
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, Any

from pydantic import Field, field_validator

from reviewguard.schemas.review import CommitSnapshot
from reviewguard.schemas.tool import ToolArguments, ToolErrorCode
from reviewguard.tools.git import GitRepository
from reviewguard.tools.git_diff import GitDiff
from reviewguard.tools.registry import ReadOnlyTool, ToolExecutionError
from reviewguard.tools.snapshot_diff import snapshot_source
from reviewguard.tools.snapshot_files import (
    ListFilesArguments,
    is_snapshot_path,
    query_snapshot,
    snapshot_entries,
)

SEARCH_PERMISSION = "repository:search"
READ_HISTORY_PERMISSION = "repository:read_history"
_TIMEOUT_SECONDS = 5
_MAX_SEARCH_BYTES = 8 * 1024 * 1024
_MAX_SEARCH_FILES = 4096
_MAX_MATCH_RECORD_BYTES = 128 * 1024
_MAX_OUTPUT_BYTES = 32 * 1024


class QueryScope(ToolArguments):
    """限制返回记录数，可用相对路径选择单一文件或目录。"""

    path: Annotated[str, Field(min_length=1, max_length=4096)] | None = None
    limit: Annotated[int, Field(ge=1, le=100)] = 20

    @field_validator("path")
    @classmethod
    def validate_path(cls, path: str | None) -> str | None:
        """接受规范的 UTF-8 Git 相对路径。"""
        if path is not None and not is_snapshot_path(path):
            raise ValueError("路径必须是规范的 Git 仓库相对路径")
        return path


class SearchArguments(ListFilesArguments, QueryScope):
    """在固定版本中按区分大小写的字面单行文本查找。"""

    query: Annotated[str, Field(min_length=1, max_length=256)]

    @field_validator("query")
    @classmethod
    def validate_query(cls, query: str) -> str:
        """接受非空的单行查询。"""
        if any(char in query for char in "\x00\r\n"):
            raise ValueError("查询必须是单行文本")
        return query


class SymbolArguments(ListFilesArguments, QueryScope):
    """在固定版本中按区分大小写的完整标识符查找。"""

    symbol: Annotated[str, Field(min_length=1, max_length=256)]

    @field_validator("symbol")
    @classmethod
    def validate_symbol(cls, symbol: str) -> str:
        """接受 Unicode 标识符。"""
        if not symbol.isidentifier():
            raise ValueError("符号必须是标识符")
        return symbol


def snapshot_search_tools(diff: GitDiff, root: Path) -> tuple[ReadOnlyTool[Any], ...]:
    """将三项只读查询绑定到已捕获的仓库和版本。"""

    async def search(
        args: SearchArguments | SymbolArguments,
    ) -> AsyncGenerator[str, None]:
        snapshot = diff.base if args.side == "base" else diff.head

        def load(repository: GitRepository) -> list[tuple[str, bytes]]:
            entries = snapshot_entries(repository, diff, args.side)
            remaining = _MAX_SEARCH_BYTES
            selected = sorted(
                (
                    entry
                    for entry in entries
                    if args.path is None
                    or entry.path == args.path
                    or entry.path.startswith(args.path + "/")
                ),
                key=lambda entry: entry.path,
            )
            if len(selected) > _MAX_SEARCH_FILES:
                raise ToolExecutionError(ToolErrorCode.OUTPUT_LIMIT)
            files = []
            for entry in selected:
                data = repository.snapshot_blob(snapshot, entry)
                remaining -= len(data)
                if remaining < 0:
                    raise ToolExecutionError(ToolErrorCode.OUTPUT_LIMIT)
                if b"\0" in data or not _is_utf8(data):
                    continue
                files.append((entry.path, data))
            return files

        files = await query_snapshot(root, load, timeout_seconds=_TIMEOUT_SECONDS)
        matches = await _find_matches(files, args)
        yield _record(
            side=args.side,
            snapshot=snapshot_source(snapshot),
            has_more=len(matches) > args.limit,
        )
        for match in matches[: args.limit]:
            yield _record(**match)

    async def get_history(args: QueryScope) -> AsyncGenerator[str, None]:
        base = None
        if isinstance(diff.head, CommitSnapshot):
            head = diff.head
            if isinstance(diff.base, CommitSnapshot):
                base = diff.base
        elif isinstance(diff.base, CommitSnapshot):
            head = diff.base
        else:
            head = diff.worktree_history_head

        commits = (
            await query_snapshot(
                root,
                lambda repo: repo.snapshot_history(
                    head, base=base, path=args.path, limit=args.limit + 1
                ),
                timeout_seconds=_TIMEOUT_SECONDS,
            )
            if head is not None
            else ()
        )
        yield _record(
            head=snapshot_source(head) if head else None,
            base=snapshot_source(base) if base else None,
            has_more=len(commits) > args.limit,
        )
        for commit, subject in commits[: args.limit]:
            yield _record(commit_id=commit, subject=subject)

    return (
        ReadOnlyTool(
            "search_code",
            "在指定快照侧按字面文本查找，返回仓库相对路径和行号。",
            SEARCH_PERMISSION,
            SearchArguments,
            search,
            _MAX_OUTPUT_BYTES,
            _TIMEOUT_SECONDS,
        ),
        ReadOnlyTool(
            "find_symbol",
            "在指定快照侧按完整标识符查找，返回匹配文本所在行。",
            SEARCH_PERMISSION,
            SymbolArguments,
            search,
            _MAX_OUTPUT_BYTES,
            _TIMEOUT_SECONDS,
        ),
        ReadOnlyTool(
            "get_git_history",
            "查询本次审查固定的提交历史，可按仓库相对路径过滤。",
            READ_HISTORY_PERMISSION,
            QueryScope,
            get_history,
            _MAX_OUTPUT_BYTES,
            _TIMEOUT_SECONDS,
        ),
    )


async def _find_matches(
    files: list[tuple[str, bytes]], args: SearchArguments | SymbolArguments
) -> list[dict[str, object]]:
    if not files:
        return []

    with TemporaryDirectory(prefix="reviewguard-search-") as directory:
        # 使用连续文件名保持快照路径顺序，并避开本机文件系统的路径和大小写规则。
        for index, (_, data) in enumerate(files):
            await asyncio.sleep(0)
            (Path(directory) / f"{index:06d}").write_bytes(data)

        pattern = args.query if isinstance(args, SearchArguments) else args.symbol
        word = ("--word-regexp",) if isinstance(args, SymbolArguments) else ()
        try:
            process = await asyncio.create_subprocess_exec(
                "rg",
                "--no-config",
                "--no-ignore",
                "--encoding=none",
                "--json",
                "--fixed-strings",
                "--sort=path",
                f"--max-count={args.limit + 1}",
                *word,
                "-e",
                pattern,
                "--",
                ".",
                cwd=directory,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
                limit=_MAX_MATCH_RECORD_BYTES,
            )
        except FileNotFoundError:
            raise ToolExecutionError(ToolErrorCode.DEPENDENCY_UNAVAILABLE) from None

        assert process.stdout is not None
        matches = []
        try:
            while True:
                try:
                    line = await process.stdout.readline()
                except ValueError:
                    raise ToolExecutionError(ToolErrorCode.OUTPUT_LIMIT) from None
                if not line:
                    break
                event = json.loads(line)
                if event["type"] == "match":
                    match = event["data"]
                    index = int(Path(match["path"]["text"]).name)
                    matches.append(
                        {
                            "path": files[index][0],
                            "line": match["line_number"],
                            "text": match["lines"]["text"],
                        }
                    )
                    if len(matches) > args.limit:
                        return matches
            if await process.wait() not in {0, 1}:
                raise ToolExecutionError(ToolErrorCode.EXECUTION_FAILED)
            return matches
        finally:
            if process.returncode is None:
                # 排空管道后回收进程，避免在读到上限时等待仍在写入的子进程。
                try:
                    process.kill()
                except ProcessLookupError:
                    pass
                await process.communicate()


def _is_utf8(data: bytes) -> bool:
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return True


def _record(**fields: object) -> str:
    return json.dumps(fields) + "\n"
