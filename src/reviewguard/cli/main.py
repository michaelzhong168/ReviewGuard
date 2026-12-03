"""解析本地审查命令，分别输出报告和诊断。"""

import sys
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.markdown import Markdown

from reviewguard.reporting.render import render_json, render_markdown
from reviewguard.schemas.review import (
    BranchComparison,
    CommitRange,
    ReviewMode,
    ReviewRequest,
    ReviewSource,
    ReviewStatus,
    StagedChanges,
    UnstagedChanges,
)


class _OutputFormat(StrEnum):
    TERMINAL = "terminal"
    JSON = "json"
    MARKDOWN = "markdown"


_EXIT_CODES = {
    ReviewStatus.COMPLETED: 0,
    ReviewStatus.EMPTY_DIFF: 0,
    ReviewStatus.PARTIAL: 1,
    ReviewStatus.FAILED: 1,
    ReviewStatus.CANCELLED: 130,
}

app = typer.Typer(add_completion=False, pretty_exceptions_show_locals=False)


def _source(
    *, staged: bool, unstaged: bool, base: str | None, head: str | None
) -> ReviewSource:
    if sum((staged, unstaged, base is not None)) != 1 or (
        head is not None and base is None
    ):
        raise typer.BadParameter(
            "请选择 --staged、--unstaged、--base 或 --base 与 --head。"
        )
    if staged:
        return StagedChanges(kind="staged")
    if unstaged:
        return UnstagedChanges(kind="unstaged")
    if base is None or not base.strip() or (head is not None and not head.strip()):
        raise typer.BadParameter("Git 引用必须为非空字符串。")
    if head is None:
        return BranchComparison(kind="branch", base=base)
    return CommitRange(kind="commits", base=base, head=head)


@app.command()
def review(
    staged: Annotated[
        bool, typer.Option("--staged", help="比较 HEAD 与暂存区。", show_default=False)
    ] = False,
    unstaged: Annotated[
        bool,
        typer.Option(
            "--unstaged", help="比较暂存区与已跟踪的工作区文件。", show_default=False
        ),
    ] = False,
    base: Annotated[
        str | None, typer.Option(help="比较基准。单独使用时取与 HEAD 的共同祖先。")
    ] = None,
    head: Annotated[
        str | None, typer.Option(help="与 --base 一起使用，直接比较两个提交。")
    ] = None,
    output_format: Annotated[
        _OutputFormat, typer.Option("--format", help="报告输出格式。")
    ] = _OutputFormat.TERMINAL,
    mode: Annotated[
        ReviewMode, typer.Option(help="基础或只读 Agent 审查。")
    ] = ReviewMode.BASIC,
    model: Annotated[
        str, typer.Option(envvar="LLM_MODEL", help="百炼模型名称。")
    ] = "qwen3.7-plus",
) -> None:
    """审查当前 Git 仓库中选定的变更。"""
    source = _source(staged=staged, unstaged=unstaged, base=base, head=head)
    if not model.strip():
        raise typer.BadParameter("模型名称必须为非空字符串。", param_hint="--model")

    from reviewguard.bootstrap import run_review

    directory = Path.cwd()
    repository_id = (
        directory.name.encode("utf-8", errors="replace").decode().strip() or "."
    )
    request = ReviewRequest(repository_id=repository_id, source=source)
    try:
        report = run_review(directory, request, model=model.strip(), mode=mode)
    except KeyboardInterrupt:
        typer.echo("审查已取消。", err=True)
        raise typer.Exit(130) from None

    if output_format is _OutputFormat.JSON:
        sys.stdout.write(render_json(report))
    elif output_format is _OutputFormat.MARKDOWN:
        sys.stdout.write(render_markdown(report))
    else:
        Console().print(Markdown(render_markdown(report), hyperlinks=False))

    if report.issue is not None:
        typer.echo(f"{report.issue.message} ({report.issue.code})", err=True)
    raise typer.Exit(_EXIT_CODES[report.status])


def main() -> None:
    """运行安装后的 reviewguard 命令。"""
    app()
