"""为探索工具呈现已采集的 Git 差异。"""

import json
from collections.abc import AsyncGenerator

from reviewguard.schemas.review import CommitSnapshot
from reviewguard.schemas.tool import ToolArguments
from reviewguard.tools.git_diff import GitDiff, LocalSnapshot
from reviewguard.tools.registry import ReadOnlyTool

READ_DIFF_PERMISSION = "repository:read_diff"


class GetDiffArguments(ToolArguments):
    """固定差异无需模型提供路径、版本或仓库选择。"""


def snapshot_diff_tool(diff: GitDiff) -> ReadOnlyTool[GetDiffArguments]:
    """绑定当前快照，最多返回 32 KiB，单次执行上限为 2 秒。

    内容为 JSON Lines，按快照、文件和变更行顺序输出。截断时末行
    可能不完整。非 UTF-8 的路径以 JSON 转义表示，文本字节替换为 U+FFFD。
    """

    async def get_diff(_: GetDiffArguments) -> AsyncGenerator[str, None]:
        yield (
            json.dumps(
                {"base": snapshot_source(diff.base), "head": snapshot_source(diff.head)}
            )
            + "\n"
        )
        for file in diff.files:
            yield (
                json.dumps(
                    {
                        "operation": file.operation,
                        "base_path": file.base.path if file.base else None,
                        "head_path": file.head.path if file.head else None,
                        "skip_reason": file.skip_reason,
                    }
                )
                + "\n"
            )
            for hunk in file.hunks:
                for line in hunk.lines:
                    yield (
                        json.dumps(
                            {
                                "base_line": line.base_line,
                                "head_line": line.head_line,
                                "text": line.content.decode("utf-8", errors="replace"),
                                "has_newline": line.has_newline,
                            }
                        )
                        + "\n"
                    )

    return ReadOnlyTool(
        name="get_diff",
        description="读取本次审查捕获的差异、快照标识及新旧行号。无需参数。",
        permission=READ_DIFF_PERMISSION,
        arguments=GetDiffArguments,
        handler=get_diff,
        max_output_bytes=32 * 1024,
        timeout_seconds=2,
    )


def snapshot_source(snapshot: CommitSnapshot | LocalSnapshot) -> dict[str, str]:
    """返回固定提交或本地快照的来源标识。"""
    if isinstance(snapshot, CommitSnapshot):
        return {"commit_id": snapshot.commit_id}
    return {"tree_id": snapshot.tree_id}
