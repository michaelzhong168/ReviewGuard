"""列出并读取本次审查的固定仓库版本。"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator, Callable
from io import StringIO
from itertools import islice
from pathlib import Path
from threading import Event
from typing import Annotated, Literal

from pydantic import Field, field_validator, model_validator

from reviewguard.schemas.review import CommitSnapshot
from reviewguard.schemas.tool import ToolArguments, ToolErrorCode
from reviewguard.tools.git import GitOutputLimitError, GitRepository, GitTimeoutError
from reviewguard.tools.git_diff import (
    DiffSkipReason,
    GitDiff,
    GitFileVersion,
    LocalSnapshot,
)
from reviewguard.tools.registry import ReadOnlyTool, ToolExecutionError
from reviewguard.tools.snapshot_diff import snapshot_source

READ_FILES_PERMISSION = "repository:read_files"
_TIMEOUT_SECONDS = 2
_MAX_OUTPUT_BYTES = 32 * 1024
_REGULAR_MODES = {"100644", "100755"}
type _Snapshot = CommitSnapshot | LocalSnapshot
type _LineNumber = Annotated[int, Field(ge=1)]


class ListFilesArguments(ToolArguments):
    """选择已捕获的一侧。"""

    side: Literal["base", "head"]


class ReadFileArguments(ListFilesArguments):
    """选择文件和从 1 开始的闭区间。省略结束行时读取到文件末尾。"""

    path: Annotated[str, Field(min_length=1, max_length=4096)]
    start_line: _LineNumber = 1
    end_line: _LineNumber | None = None

    @field_validator("path")
    @classmethod
    def validate_path(cls, path: str) -> str:
        """接受规范的 UTF-8 Git 相对路径。"""
        if not is_snapshot_path(path):
            raise ValueError("路径必须是规范的 UTF-8 Git 仓库相对路径")
        return path

    @model_validator(mode="after")
    def validate_range(self) -> ReadFileArguments:
        """结束行不能早于起始行。"""
        if self.end_line is not None and self.end_line < self.start_line:
            raise ValueError("结束行不能早于起始行")
        return self


def snapshot_file_tools(
    diff: GitDiff,
    root: Path,
    *,
    allowed_paths: frozenset[tuple[str, str]] | None = None,
) -> tuple[ReadOnlyTool[ListFilesArguments], ReadOnlyTool[ReadFileArguments]]:
    """为已捕获版本提供清单与文本行，输出采用有界 JSON Lines。"""

    async def list_files(args: ListFilesArguments) -> AsyncGenerator[str, None]:
        snapshot = diff.base if args.side == "base" else diff.head
        files = await query_snapshot(
            root, lambda repo: snapshot_entries(repo, diff, args.side)
        )
        yield _record(side=args.side, snapshot=snapshot_source(snapshot))
        for file in files:
            if (
                allowed_paths is not None
                and (args.side, file.path) not in allowed_paths
            ):
                continue
            yield _record(path=file.path)

    def read_text(
        repository: GitRepository, snapshot: _Snapshot, args: ReadFileArguments
    ) -> str:
        if allowed_paths is not None and (args.side, args.path) not in allowed_paths:
            raise ToolExecutionError(ToolErrorCode.FILE_NOT_FOUND)
        allowed = readable_entry(diff, args.side)
        for file in repository.snapshot_files(snapshot):
            if file.path != args.path:
                continue
            if not allowed(file):
                raise ToolExecutionError(ToolErrorCode.UNSUPPORTED_FILE)
            data = repository.snapshot_blob(snapshot, file)
            if b"\0" in data:
                raise ToolExecutionError(ToolErrorCode.UNSUPPORTED_FILE)
            try:
                return data.decode("utf-8")
            except UnicodeDecodeError:
                raise ToolExecutionError(ToolErrorCode.UNSUPPORTED_FILE) from None
        raise ToolExecutionError(ToolErrorCode.FILE_NOT_FOUND)

    async def read_file(args: ReadFileArguments) -> AsyncGenerator[str, None]:
        snapshot = diff.base if args.side == "base" else diff.head
        text = await query_snapshot(root, lambda repo: read_text(repo, snapshot, args))
        line_count = text.count("\n") + bool(text and not text.endswith("\n"))
        end_line = line_count if args.end_line is None else args.end_line
        empty = not line_count and args.start_line == 1 and args.end_line is None
        if not empty and (args.start_line > line_count or end_line > line_count):
            raise ToolExecutionError(ToolErrorCode.LINE_RANGE_OUT_OF_BOUNDS)
        yield _record(
            side=args.side,
            snapshot=snapshot_source(snapshot),
            path=args.path,
            start_line=None if empty else args.start_line,
            end_line=None if empty else end_line,
            line_count=line_count,
        )
        with StringIO(text) as lines:
            selected = islice(lines, args.start_line - 1, end_line)
            for number, line in enumerate(selected, args.start_line):
                yield _record(line=number, text=line)

    return (
        ReadOnlyTool(
            name="list_files",
            description="列出指定快照侧的普通文件路径。文件编码在读取时校验。",
            permission=READ_FILES_PERMISSION,
            arguments=ListFilesArguments,
            handler=list_files,
            max_output_bytes=_MAX_OUTPUT_BYTES,
            timeout_seconds=_TIMEOUT_SECONDS,
        ),
        ReadOnlyTool(
            name="read_file",
            description="读取指定快照侧的 UTF-8 文件。行号从 1 开始，区间包含两端。",
            permission=READ_FILES_PERMISSION,
            arguments=ReadFileArguments,
            handler=read_file,
            max_output_bytes=_MAX_OUTPUT_BYTES,
            timeout_seconds=_TIMEOUT_SECONDS,
        ),
    )


def readable_entry(
    diff: GitDiff, side: Literal["base", "head"]
) -> Callable[[GitFileVersion], bool]:
    """应用固定快照的路径、Git 文件类型和过滤器限制。"""
    excluded = {
        file.head.path
        for file in diff.files
        if side == "head"
        and file.head is not None
        and file.skip_reason is DiffSkipReason.FILTER
    }

    def allowed(file: GitFileVersion) -> bool:
        return (
            file.mode in _REGULAR_MODES
            and file.path not in excluded
            and is_snapshot_path(file.path)
        )

    return allowed


def snapshot_entries(
    repository: GitRepository, diff: GitDiff, side: Literal["base", "head"]
) -> tuple[GitFileVersion, ...]:
    """返回指定侧允许读取的文件条目，正文须单独校验。"""
    snapshot = diff.base if side == "base" else diff.head
    allowed = readable_entry(diff, side)
    return tuple(file for file in repository.snapshot_files(snapshot) if allowed(file))


async def query_snapshot[T](
    root: Path,
    query: Callable[[GitRepository], T],
    *,
    timeout_seconds: float = _TIMEOUT_SECONDS,
) -> T:
    """在固定仓库执行有总时限的 Git 查询，映射快照工具错误。"""

    cancel_event = Event()

    def run() -> T:
        repository = GitRepository(
            root, total_timeout_seconds=timeout_seconds, cancel_event=cancel_event
        )
        if repository.root != root:
            raise ToolExecutionError(ToolErrorCode.EXECUTION_FAILED)
        return query(repository)

    worker = asyncio.create_task(asyncio.to_thread(run))
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        cancel_event.set()
        await asyncio.gather(worker, return_exceptions=True)
        raise
    except GitOutputLimitError:
        raise ToolExecutionError(ToolErrorCode.OUTPUT_LIMIT) from None
    except GitTimeoutError:
        raise ToolExecutionError(ToolErrorCode.TIMEOUT) from None


def is_snapshot_path(path: str) -> bool:
    """判断路径是否为允许读取的规范 UTF-8 Git 相对路径。"""
    try:
        encoded = path.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return (
        len(encoded) <= 4096
        and "\0" not in path
        and "\\" not in path
        and all(
            part.casefold() not in {"", ".", "..", ".git"} for part in path.split("/")
        )
    )


def _record(**fields: object) -> str:
    return json.dumps(fields) + "\n"
