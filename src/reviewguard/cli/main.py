"""解析本地审查命令，分别输出报告和诊断。"""

import sys
from enum import StrEnum
from pathlib import Path
from typing import Annotated
from uuid import uuid4

import typer
from rich.console import Console
from rich.markdown import Markdown

from reviewguard.reporting.render import render_json, render_markdown
from reviewguard.schemas.review import (
    BranchComparison,
    CommitRange,
    ReviewMode,
    ReviewReport,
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
    repo: Annotated[
        Path | None,
        typer.Option(
            help="待审查的本地 Git 仓库目录，默认使用当前目录。",
            exists=True,
            file_okay=False,
            readable=True,
            resolve_path=True,
        ),
    ] = None,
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
        ReviewMode, typer.Option(help="审查模式，可选 verified 以独立验证候选。")
    ] = ReviewMode.BASIC,
    model: Annotated[
        str, typer.Option(envvar="LLM_MODEL", help="百炼模型名称。")
    ] = "qwen3.7-plus",
    checkpoint: Annotated[
        Path | None,
        typer.Option(help="工作流的本地 SQLite 检查点文件。", dir_okay=False),
    ] = None,
    advanced_context: Annotated[
        bool, typer.Option(help="在 verified 模式启用高级上下文与本地静态分析。")
    ] = False,
    extensions: Annotated[
        Path | None,
        typer.Option(help="管理员批准的仓库外扩展 TOML 清单。", dir_okay=False),
    ] = None,
    resume: Annotated[
        str | None, typer.Option(help="从指定检查点恢复原运行 ID。")
    ] = None,
) -> None:
    """使用百炼审查本地 Git 变更。选中的代码片段会发送至配置的模型服务。"""
    if resume is not None:
        if (
            checkpoint is None
            or staged
            or unstaged
            or base is not None
            or head is not None
        ):
            raise typer.BadParameter(
                "恢复需要 --checkpoint，且使用原运行的 Git 范围。",
                param_hint="--resume",
            )
        if mode == ReviewMode.AGENT:
            raise typer.BadParameter("恢复需要工作流模式。", param_hint="--mode")
        if mode == ReviewMode.BASIC:
            mode = ReviewMode.WORKFLOW
        source = None
    else:
        source = _source(staged=staged, unstaged=unstaged, base=base, head=head)
        if checkpoint is not None and mode not in {
            ReviewMode.WORKFLOW,
            ReviewMode.VERIFIED,
        }:
            raise typer.BadParameter(
                "检查点需要 --mode workflow 或 verified。", param_hint="--checkpoint"
            )
    if advanced_context and (resume is not None or mode != ReviewMode.VERIFIED):
        raise typer.BadParameter(
            "高级上下文用于新建 verified 审查。", param_hint="--advanced-context"
        )
    if extensions is not None and (resume is not None or mode != ReviewMode.VERIFIED):
        raise typer.BadParameter(
            "扩展清单用于新建 verified 审查。", param_hint="--extensions"
        )
    if not model.strip():
        raise typer.BadParameter("模型名称必须为非空字符串。", param_hint="--model")

    from reviewguard.bootstrap import run_review

    directory = repo if repo is not None else Path.cwd()
    repository_id = (
        directory.name.encode("utf-8", errors="replace").decode().strip() or "."
    )
    request = (
        ReviewRequest(repository_id=repository_id, source=source)
        if source is not None
        else None
    )
    try:
        if mode in {ReviewMode.WORKFLOW, ReviewMode.VERIFIED}:
            report = _workflow(
                directory,
                request,
                model.strip(),
                checkpoint,
                resume,
                verify_findings=mode == ReviewMode.VERIFIED,
                advanced_context=advanced_context,
                extensions_path=extensions,
            )
        else:
            assert request is not None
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


def _workflow(
    directory: Path,
    request: ReviewRequest | None,
    model: str,
    checkpoint: Path | None,
    resume: str | None,
    *,
    verify_findings: bool,
    advanced_context: bool,
    extensions_path: Path | None,
) -> ReviewReport:
    from reviewguard.bootstrap import run_workflow_review
    from reviewguard.config.extensions import ExtensionConfigError
    from reviewguard.persistence.workflow import WorkflowStorageError
    from reviewguard.workflows.review import WorkflowError

    run_id = resume if resume is not None else uuid4().hex
    if request is not None and checkpoint is not None:
        typer.echo(f"工作流运行 ID {run_id}", err=True)
    try:
        return run_workflow_review(
            directory,
            request,
            model=model,
            checkpoint_path=checkpoint,
            run_id=run_id,
            verify_findings=verify_findings,
            advanced_context=advanced_context,
            extensions_path=extensions_path,
        )
    except (ExtensionConfigError, WorkflowError, WorkflowStorageError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from None


def main() -> None:
    """运行安装后的 reviewguard 命令。"""
    app()
