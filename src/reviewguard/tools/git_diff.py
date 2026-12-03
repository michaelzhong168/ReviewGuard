"""将 Git 差异映射到固定版本和新旧文件行。"""

import os
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path

from reviewguard.schemas.review import CommitSnapshot


class DiffOperation(StrEnum):
    """Git 原始差异中的文件操作。"""

    ADDED = "A"
    DELETED = "D"
    MODIFIED = "M"
    RENAMED = "R"
    TYPE_CHANGED = "T"


class DiffSkipReason(StrEnum):
    """无法映射为普通文本行的文件原因。"""

    BINARY = "binary"
    SYMLINK = "symlink"
    SUBMODULE = "submodule"
    TYPE_CHANGE = "type_change"
    FILTER = "external_filter"
    CONTEXT_POLICY = "context_policy"


@dataclass(frozen=True)
class GitFileVersion:
    """仓库相对路径、Git 模式与对象 ID。"""

    path: str
    mode: str
    object_id: str


@dataclass(frozen=True)
class LocalSnapshot:
    """以 Git 树 ID 标识的本地版本，含文件清单及工作区新增的对象内容。"""

    tree_id: str
    files: tuple[GitFileVersion, ...]
    worktree_blobs: Mapping[str, bytes]


@dataclass(frozen=True)
class DiffLine:
    """补丁中的一行。缺失的侧别用 None，行号从 1 开始。"""

    base_line: int | None
    head_line: int | None
    content: bytes
    has_newline: bool = True


@dataclass(frozen=True)
class DiffHunk:
    """Git 补丁区块的原始范围及映射后的行。"""

    base_start: int
    base_count: int
    head_start: int
    head_count: int
    lines: tuple[DiffLine, ...]


@dataclass(frozen=True)
class FileDiff:
    """单文件差异，按两侧分别保留路径和对象。"""

    operation: DiffOperation
    base: GitFileVersion | None
    head: GitFileVersion | None
    hunks: tuple[DiffHunk, ...]
    skip_reason: DiffSkipReason | None = None


@dataclass(frozen=True)
class GitDiff:
    """绑定到固定新旧版本的只读差异。files 为空表示没有变更。"""

    base: CommitSnapshot | LocalSnapshot
    head: CommitSnapshot | LocalSnapshot
    files: tuple[FileDiff, ...]
    repository_root: Path | None = None
    worktree_history_head: CommitSnapshot | None = None


_HUNK_HEADER = re.compile(rb"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_NO_NEWLINE = rb"\ No newline at end of file"


def _hunks(block: bytes) -> Iterator[DiffHunk]:
    lines = block.split(b"\n")
    index = 0
    while index < len(lines):
        header = lines[index]
        index += 1
        if not header.startswith(b"@@ "):
            continue
        match = _HUNK_HEADER.match(header)
        if match is None:
            raise ValueError
        base_start, base_count, head_start, head_count = (
            int(value or b"1") for value in match.groups()
        )
        base, head = base_start, head_start
        mapped: list[DiffLine] = []
        while base < base_start + base_count or head < head_start + head_count:
            line = lines[index]
            index += 1
            if line == _NO_NEWLINE:
                mapped[-1] = replace(mapped[-1], has_newline=False)
                continue
            marker = line[:1]
            if marker not in (b" ", b"-", b"+"):
                raise ValueError
            mapped.append(
                DiffLine(
                    base if marker != b"+" else None,
                    head if marker != b"-" else None,
                    line[1:],
                )
            )
            base += marker != b"+"
            head += marker != b"-"
        if index < len(lines) and lines[index] == _NO_NEWLINE:
            mapped[-1] = replace(mapped[-1], has_newline=False)
            index += 1
        if base != base_start + base_count or head != head_start + head_count:
            raise ValueError
        yield DiffHunk(base_start, base_count, head_start, head_count, tuple(mapped))


def _parse_diff(output: bytes) -> tuple[FileDiff, ...]:
    if not output:
        return ()
    raw, patch = output.split(b"\0\0", 1)
    records = iter(raw.split(b"\0"))
    blocks = iter(patch.split(b"\ndiff --git "))
    files: list[FileDiff] = []
    for record in records:
        old_mode, new_mode, old_id, new_id, status = record[1:].decode("ascii").split()
        operation = DiffOperation(status[0])
        old_path = os.fsdecode(next(records))
        new_path = (
            os.fsdecode(next(records))
            if operation is DiffOperation.RENAMED
            else old_path
        )
        base = (
            GitFileVersion(old_path, old_mode, old_id) if old_mode != "000000" else None
        )
        head = (
            GitFileVersion(new_path, new_mode, new_id) if new_mode != "000000" else None
        )
        block = next(blocks)
        reason = None
        if operation is DiffOperation.TYPE_CHANGED:
            next(blocks)
            reason = DiffSkipReason.TYPE_CHANGE
        elif "160000" in (old_mode, new_mode):
            reason = DiffSkipReason.SUBMODULE
        elif "120000" in (old_mode, new_mode):
            reason = DiffSkipReason.SYMLINK
        elif any(line.startswith(b"Binary files ") for line in block.split(b"\n")):
            reason = DiffSkipReason.BINARY
        files.append(
            FileDiff(
                operation, base, head, () if reason else tuple(_hunks(block)), reason
            )
        )
    if next(blocks, None) is not None:
        raise ValueError
    return tuple(files)
