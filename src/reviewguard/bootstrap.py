"""为不同应用入口装配 Git、模型适配器与审查用例。"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path

from reviewguard.config.settings import ConfigError, ReviewConfig, load_config
from reviewguard.context.review import (
    DiffLine,
    DiffLineLocation,
    LinePosition,
    PromptBudgetError,
    ReviewPrompt,
    build_review_prompt,
)
from reviewguard.models.bailian import (
    LLMRefusalError,
    LLMRequestError,
    LLMResponseError,
    LLMResponseTooLargeError,
    LLMResult,
    LLMTimeoutError,
    LLMTruncatedError,
    TokenUsage,
    generate_json,
    generate_text,
)
from reviewguard.review.findings import normalize_findings
from reviewguard.review.output import ReviewOutputError, parse_findings
from reviewguard.review.single import (
    CapturedDiff,
    PreparedPrompt,
    ReviewModelResult,
    ReviewStageError,
    run_once,
)
from reviewguard.schemas.review import (
    BranchComparison,
    CommitRange,
    CommitSnapshot,
    DiffSide,
    Finding,
    FindingLocation,
    IndexSnapshot,
    ReviewReport,
    ReviewRequest,
    ReviewSnapshot,
    ReviewTokenUsage,
    StagedChanges,
    UnstagedChanges,
    WorktreeSnapshot,
)
from reviewguard.tools.git import (
    GitError,
    GitOutputLimitError,
    GitReferenceError,
    GitRepository,
    GitSnapshotChangedError,
    GitTimeoutError,
)
from reviewguard.tools.git_diff import DiffSkipReason, GitDiff, LocalSnapshot
from reviewguard.tools.registry import ToolRegistry
from reviewguard.tools.snapshot_diff import snapshot_diff_tool
from reviewguard.tools.snapshot_files import snapshot_file_tools
from reviewguard.tools.snapshot_search import snapshot_search_tools


@dataclass(frozen=True)
class ReviewResources:
    """已装配的仓库和模型配置。"""

    repository: GitRepository
    model_config: ReviewConfig

    def generate(self, *, model: str, prompt: str) -> LLMResult:
        """使用装配时加载的模型配置生成文本。"""
        return generate_text(self.model_config, model=model, prompt=prompt)


def build_review_resources(
    directory: Path, *, overrides: Mapping[str, str] | None = None
) -> ReviewResources:
    """为需要 Git 和模型的审查入口装配资源。"""
    config = load_config(overrides=overrides)
    return ReviewResources(repository=GitRepository(directory), model_config=config)


def build_review_tools(diff: GitDiff, *, permissions: frozenset[str]) -> ToolRegistry:
    """用受信调用方提供的权限和固定差异装配本次审查的工具。"""
    registry = ToolRegistry(permissions=permissions)
    registry.register(snapshot_diff_tool(diff))
    if diff.repository_root is not None:
        for tool in (
            *snapshot_file_tools(diff, diff.repository_root),
            *snapshot_search_tools(diff, diff.repository_root),
        ):
            registry.register(tool)
    return registry


def run_review(
    directory: Path,
    request: ReviewRequest,
    *,
    model: str,
    overrides: Mapping[str, str] | None = None,
    timeout_seconds: float = 30,
    max_input_bytes: int = 32 * 1024,
    max_output_tokens: int = 2048,
    is_cancelled: Callable[[], bool] | None = None,
) -> ReviewReport:
    """用已授权仓库和配置的百炼业务空间执行单次审查。

    支持暂存、未暂存、共同祖先和提交范围。只有模型阶段加载百炼配置。
    输入预算按消息正文 UTF-8 字节计，输出预算按服务的 Token 限额计。
    """
    if not model.strip():
        raise ValueError("模型名必须为非空字符串")
    if type(max_input_bytes) is not int or max_input_bytes < 1:
        raise ValueError("输入字节上限必须为正整数")
    if type(max_output_tokens) is not int or max_output_tokens < 1:
        raise ValueError("输出 Token 上限必须为正整数")

    def capture(request: ReviewRequest, remaining: float) -> CapturedDiff[GitDiff]:
        return _capture_review_diff(directory, request, remaining)

    def prepare(diff: GitDiff) -> PreparedPrompt[ReviewPrompt]:
        return _prepare_review_prompt(diff, max_input_bytes)

    def generate(prompt: ReviewPrompt, remaining: float) -> ReviewModelResult:
        try:
            config = load_config(overrides=overrides)
            config = replace(
                config, timeout_seconds=min(config.timeout_seconds, remaining)
            )
            result = generate_json(
                config,
                model=model,
                system_prompt=prompt.system_message,
                prompt=prompt.user_message,
                max_output_tokens=max_output_tokens,
            )
        except ConfigError as error:
            raise ReviewStageError("model_configuration_invalid", str(error)) from None
        except LLMTimeoutError as error:
            raise ReviewStageError("model_timeout", str(error)) from None
        except LLMRequestError as error:
            raise ReviewStageError("model_request_failed", str(error)) from None
        except LLMResponseError as error:
            code = "model_response_invalid"
            if isinstance(error, LLMResponseTooLargeError):
                code = "model_response_too_large"
            elif isinstance(error, LLMTruncatedError):
                code = "model_truncated"
            elif isinstance(error, LLMRefusalError):
                code = "model_refused"
            raise ReviewStageError(
                code, str(error), usage=_report_usage(error.usage)
            ) from None
        return ReviewModelResult(result.text, _report_usage(result.usage))

    return run_once(
        request,
        capture=capture,
        build_prompt=prepare,
        generate=generate,
        parse=_parse_review_findings,
        locate=_locate_review_findings,
        timeout_seconds=timeout_seconds,
        is_cancelled=is_cancelled,
    )


def _capture_review_diff(
    directory: Path, request: ReviewRequest, remaining: float
) -> CapturedDiff[GitDiff]:
    try:
        repository = GitRepository(directory, total_timeout_seconds=remaining)
        match request.source:
            case StagedChanges():
                diff = repository.capture_staged()
            case UnstagedChanges():
                diff = repository.capture_unstaged()
            case BranchComparison(base=base):
                diff = repository.capture_branch(base)
            case CommitRange(base=base, head=head):
                diff = repository.capture_commits(base, head)
    except GitTimeoutError as error:
        raise ReviewStageError("git_timeout", str(error)) from None
    except GitOutputLimitError as error:
        raise ReviewStageError("git_output_limit", str(error)) from None
    except GitSnapshotChangedError as error:
        raise ReviewStageError("git_snapshot_changed", str(error)) from None
    except GitReferenceError as error:
        raise ReviewStageError("git_reference_invalid", str(error)) from None
    except GitError as error:
        raise ReviewStageError("git_capture_failed", str(error)) from None

    if isinstance(diff.base, LocalSnapshot):
        assert isinstance(diff.head, LocalSnapshot)
        snapshot = ReviewSnapshot(
            base_commit=None,
            base_index=IndexSnapshot(kind="index", snapshot_id=diff.base.tree_id),
            head=WorktreeSnapshot(kind="worktree", snapshot_id=diff.head.tree_id),
        )
    else:
        head_snapshot = diff.head
        if isinstance(head_snapshot, LocalSnapshot):
            head_snapshot = IndexSnapshot(
                kind="index", snapshot_id=head_snapshot.tree_id
            )
        assert isinstance(diff.base, CommitSnapshot)
        snapshot = ReviewSnapshot(base_commit=diff.base.commit_id, head=head_snapshot)
    return CapturedDiff(snapshot, diff if diff.files else None)


def _prepare_review_prompt(
    diff: GitDiff, max_input_bytes: int
) -> PreparedPrompt[ReviewPrompt]:
    lines = []
    omitted_changes = False
    filtered_files = 0
    for file in diff.files:
        if file.skip_reason is DiffSkipReason.FILTER:
            filtered_files += 1
        invalid_path = any(
            version is not None
            and (
                not version.path.strip()
                or version.path != version.path.encode(errors="replace").decode()
            )
            for version in (file.base, file.head)
        )
        if file.skip_reason is not None or not file.hunks or invalid_path:
            omitted_changes = True
            continue
        for hunk in file.hunks:
            for line in hunk.lines:
                base = (
                    LinePosition(file.base.path, line.base_line)
                    if (file.base is not None and line.base_line is not None)
                    else None
                )
                head = (
                    LinePosition(file.head.path, line.head_line)
                    if (file.head is not None and line.head_line is not None)
                    else None
                )
                location = DiffLineLocation(base, head)
                try:
                    text = line.content.decode("utf-8")
                except UnicodeDecodeError:
                    omitted_changes |= not location.is_context
                    continue
                lines.append(DiffLine(location, text, has_newline=line.has_newline))

    try:
        prompt = build_review_prompt(lines, max_input_bytes=max_input_bytes)
    except PromptBudgetError as error:
        raise ReviewStageError("input_budget_exhausted", str(error)) from None
    omission_detail = (
        f"。已跳过 {filtered_files} 个声明外部 Git 过滤器的文件"
        if filtered_files
        else ""
    )
    if all(location.is_context for location in prompt.included_locations):
        return PreparedPrompt(
            None, omitted_changes=True, omission_detail=omission_detail
        )
    omitted_changes |= any(
        not location.is_context for location in prompt.omitted_locations
    )
    return PreparedPrompt(
        prompt, omitted_changes=omitted_changes, omission_detail=omission_detail
    )


def _parse_review_findings(text: str) -> list[Finding]:
    try:
        return parse_findings(text)
    except ReviewOutputError as error:
        raise ReviewStageError(error.code, str(error)) from None


def _locate_review_findings(
    findings: list[Finding], snapshot: ReviewSnapshot, prompt: ReviewPrompt
) -> tuple[list[Finding], bool]:
    if not findings:
        return [], False

    diff_locations = []
    changed_locations = []
    for location in prompt.included_locations:
        for side, position in (
            (DiffSide.BASE, location.base),
            (DiffSide.HEAD, location.head),
        ):
            if position is None:
                continue
            mapped = FindingLocation(
                path=position.path,
                side=side,
                start_line=position.line,
                end_line=position.line,
            )
            diff_locations.append(mapped)
            if not location.is_context:
                changed_locations.append(mapped)

    normalized = normalize_findings(
        findings,
        snapshot=snapshot,
        diff_locations=diff_locations,
        changed_locations=changed_locations,
    )
    return [entry.finding for entry in normalized.located], bool(
        normalized.unlocated_indices
    )


def _report_usage(usage: TokenUsage | None) -> ReviewTokenUsage | None:
    if usage is None:
        return None
    return ReviewTokenUsage(
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        total_tokens=usage.total_tokens,
    )
