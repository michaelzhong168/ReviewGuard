"""为不同应用入口装配 Git、模型适配器与审查用例。"""

import asyncio
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from math import isfinite
from pathlib import Path
from threading import Event
from time import monotonic, time
from typing import TYPE_CHECKING
from uuid import uuid4

from reviewguard.agents.agent_loop import AgentTools
from reviewguard.config.extensions import (
    ExtensionConfigError,
    Extensions,
    load_extensions,
)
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
    LLMRateLimitError,
    LLMRefusalError,
    LLMRequestError,
    LLMResponseError,
    LLMResponseTooLargeError,
    LLMResult,
    LLMTimeoutError,
    LLMToolUnsupportedError,
    LLMTruncatedError,
    TokenUsage,
    generate_agent_turn,
    generate_json,
    generate_text,
)
from reviewguard.review.agent_review import AGENT_INSTRUCTIONS, explore_review
from reviewguard.review.findings import NormalizedFindings, normalize_findings
from reviewguard.review.output import ReviewOutputError, parse_findings
from reviewguard.review.single import (
    CapturedDiff,
    PreparedPrompt,
    ReviewModelResult,
    ReviewStageError,
    run_once,
)
from reviewguard.schemas.agent import AgentHistory
from reviewguard.schemas.model import ModelTurn, ToolDefinition
from reviewguard.schemas.review import (
    BranchComparison,
    CommitRange,
    CommitSnapshot,
    DiffCoverage,
    DiffSide,
    Finding,
    FindingLocation,
    IndexSnapshot,
    ReviewMode,
    ReviewReport,
    ReviewRequest,
    ReviewSnapshot,
    ReviewTokenUsage,
    StagedChanges,
    UnstagedChanges,
    WorktreeSnapshot,
)
from reviewguard.schemas.workflow import WorkflowBudget, WorkflowEvent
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
from reviewguard.tools.snapshot_diff import READ_DIFF_PERMISSION, snapshot_diff_tool
from reviewguard.tools.snapshot_files import READ_FILES_PERMISSION, snapshot_file_tools
from reviewguard.tools.snapshot_search import SEARCH_PERMISSION, snapshot_search_tools

if TYPE_CHECKING:
    from contextlib import AbstractAsyncContextManager
    from uuid import UUID

    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

    from reviewguard.config.service import ServiceSettings
    from reviewguard.persistence.service import TaskRun
    from reviewguard.service_resources import ServiceResources
    from reviewguard.workflows.review import WorkflowDependencies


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
    mode: ReviewMode = ReviewMode.BASIC,
    overrides: Mapping[str, str] | None = None,
    timeout_seconds: float = 30,
    max_input_bytes: int = 32 * 1024,
    max_output_tokens: int = 2048,
    is_cancelled: Callable[[], bool] | None = None,
) -> ReviewReport:
    """用已授权仓库和配置的百炼业务空间执行单次审查。

    支持暂存、未暂存、共同祖先和提交范围。只有模型阶段加载百炼配置。
    Agent 模式从同步入口启动有界事件循环。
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

    mode = ReviewMode(mode)
    if mode in {ReviewMode.WORKFLOW, ReviewMode.VERIFIED}:
        return run_workflow_review(
            directory,
            request,
            model=model,
            overrides=overrides,
            timeout_seconds=timeout_seconds,
            max_input_bytes=max_input_bytes,
            max_output_tokens=max_output_tokens,
            is_cancelled=is_cancelled,
            verify_findings=mode == ReviewMode.VERIFIED,
        )
    prompt_limit = max_input_bytes
    if mode == ReviewMode.AGENT:
        prompt_limit -= len(AGENT_INSTRUCTIONS.encode())

    def prepare(diff: GitDiff) -> PreparedPrompt[tuple[ReviewPrompt, GitDiff]]:
        prepared = _prepare_review_prompt(diff, prompt_limit)
        return PreparedPrompt(
            (prepared.payload, diff) if prepared.payload is not None else None,
            prepared.omitted_changes,
            prepared.omission_detail,
            prepared.coverage,
        )

    def generate(
        payload: tuple[ReviewPrompt, GitDiff], remaining: float
    ) -> ReviewModelResult:
        prompt, diff = payload
        deadline = monotonic() + remaining
        with _map_review_model_errors():
            config = load_config(overrides=overrides)
            config = replace(
                config, timeout_seconds=min(config.timeout_seconds, remaining)
            )
            if mode == ReviewMode.AGENT:

                async def turn(
                    history: AgentHistory, tools: tuple[ToolDefinition, ...]
                ) -> ModelTurn:
                    with _map_review_model_errors():
                        return await generate_agent_turn(
                            history,
                            tools,
                            config=config,
                            model=model,
                            max_output_tokens=max_output_tokens,
                        )

                registry = build_review_tools(
                    diff,
                    permissions=_REVIEW_TOOL_PERMISSIONS,
                )

                async def explore() -> ReviewModelResult:
                    return await explore_review(
                        prompt,
                        model=turn,
                        registry=registry,
                        timeout_seconds=max(deadline - monotonic(), 1e-9),
                    )

                return asyncio.run(explore())
            result = generate_json(
                config,
                model=model,
                system_prompt=prompt.system_message,
                prompt=prompt.user_message,
                max_output_tokens=max_output_tokens,
            )
        return ReviewModelResult(result.text, _report_usage(result.usage))

    def locate(
        findings: list[Finding],
        snapshot: ReviewSnapshot,
        payload: tuple[ReviewPrompt, GitDiff],
    ) -> tuple[list[Finding], bool]:
        return _locate_review_findings(findings, snapshot, payload[0])

    return run_once(
        request,
        capture=capture,
        build_prompt=prepare,
        generate=generate,
        parse=_parse_review_findings,
        locate=locate,
        timeout_seconds=timeout_seconds,
        is_cancelled=is_cancelled,
    )


_REVIEW_TOOL_PERMISSIONS = frozenset(
    {READ_DIFF_PERMISSION, READ_FILES_PERMISSION, SEARCH_PERMISSION}
)


def run_workflow_review(
    directory: Path,
    request: ReviewRequest | None,
    *,
    model: str,
    checkpoint_path: Path | None = None,
    run_id: str | None = None,
    overrides: Mapping[str, str] | None = None,
    timeout_seconds: float = 30,
    max_input_bytes: int = 32 * 1024,
    max_output_tokens: int = 2048,
    is_cancelled: Callable[[], bool] | None = None,
    verify_findings: bool = False,
    max_verification_candidates: int = 4,
    advanced_context: bool = False,
    extensions_path: Path | None = None,
    compact_verification_context: bool = False,
    on_workflow_events: Callable[[tuple[WorkflowEvent, ...]], None] | None = None,
) -> ReviewReport:
    """在可选的本地 SQLite 检查点上运行或恢复审查。

    省略 request 时必须提供数据库和原运行 ID。持久化运行在当前目录范围内
    恢复。恢复沿用原先的模型名、预算和 Git 版本。
    可选回调在图执行完成后接收运行事件。紧凑验证选项随检查点保存。
    """
    from reviewguard.persistence.workflow import open_workflow_checkpointer
    from reviewguard.workflows.review import WorkflowError, run_review_graph

    if request is None and (checkpoint_path is None or run_id is None):
        raise WorkflowError("恢复需要 SQLite 检查点和原运行 ID")
    if not model.strip():
        raise ValueError("模型名必须为非空字符串")
    if not isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("审查超时必须为有限正数")
    extensions = None
    if extensions_path is not None:
        if request is None or not verify_findings:
            raise ExtensionConfigError("扩展清单用于新建 verified 审查")
        try:
            repository = GitRepository(directory, total_timeout_seconds=timeout_seconds)
            root = repository.root.resolve()
            manifest = extensions_path.resolve()
        except (GitError, OSError, RuntimeError):
            raise ExtensionConfigError("无法确认扩展清单的仓库授权范围") from None
        if manifest.is_relative_to(root):
            raise ExtensionConfigError("管理员扩展清单必须位于被审查仓库之外")
        extensions = load_extensions(manifest)
        if (
            not Path(extensions.repository).is_absolute()
            or Path(extensions.repository) != root
        ):
            raise ExtensionConfigError("扩展清单未授权当前仓库的绝对根路径")
        if extensions.enabled and checkpoint_path is not None:
            raise ExtensionConfigError("启用扩展的审查使用内存工作流")
    dependencies = _workflow_dependencies(
        directory, overrides, is_cancelled, extensions=extensions
    )
    budget = WorkflowBudget(
        expires_at=time() + timeout_seconds,
        max_verification_candidates=max_verification_candidates,
        max_input_bytes=max_input_bytes,
        max_output_tokens=max_output_tokens,
    )
    scope = _workflow_scope(directory)

    async def execute() -> ReviewReport:
        async with open_workflow_checkpointer(
            checkpoint_path, existing=request is None
        ) as checkpointer:
            state = await run_review_graph(
                checkpointer,
                dependencies,
                request=request,
                run_id=uuid4().hex if run_id is None else run_id,
                repository_scope=scope,
                model=model,
                budget=budget,
                verify_findings=verify_findings,
                advanced_context=advanced_context,
                compact_verification_context=compact_verification_context,
            )
        assert state.report is not None
        if on_workflow_events is not None:
            on_workflow_events(state.events)
        return state.report

    return asyncio.run(execute())


def _workflow_scope(directory: Path) -> str:
    path = directory.resolve()
    metadata = path.stat()
    return sha256(
        f"{path}:{metadata.st_dev}:{metadata.st_ino}".encode(errors="surrogateescape")
    ).hexdigest()


def _workflow_dependencies(
    directory: Path,
    overrides: Mapping[str, str] | None,
    is_cancelled: Callable[[], bool] | None = None,
    *,
    extensions: Extensions | None = None,
) -> "WorkflowDependencies":
    from reviewguard.context.extensions import EXTENSION_INSTRUCTIONS, enrich
    from reviewguard.integrations.mcp.readonly import (
        MCP_PERMISSION,
        discover,
        readonly_tool,
    )
    from reviewguard.schemas.context import ContextManifest, ExternalTool
    from reviewguard.workflows.review import WorkflowDependencies, WorkflowInput

    use_extensions = extensions is not None and extensions.enabled
    permissions = _REVIEW_TOOL_PERMISSIONS
    if extensions is not None and extensions.enable_mcp:
        permissions |= frozenset({MCP_PERMISSION})

    async def capture(
        request: ReviewRequest, fixed: ReviewSnapshot | None, remaining: float
    ) -> WorkflowInput:
        cancelled = Event()
        try:
            captured = await asyncio.to_thread(
                _capture_review_diff,
                directory,
                request,
                max(remaining, 1e-9),
                fixed=fixed,
                cancel_event=cancelled,
            )
        finally:
            cancelled.set()
        diff = captured.changes
        digest = sha256(captured.snapshot.model_dump_json().encode())
        if diff is None:
            return WorkflowInput(
                captured.snapshot,
                digest.hexdigest(),
                lambda _: PreparedPrompt(None),
                None,
            )
        if use_extensions and (
            diff.repository_root is None
            or diff.repository_root.resolve() != Path(extensions.repository)
        ):
            raise ReviewStageError(
                "extension_scope_changed", "扩展清单的仓库授权范围已变化"
            )
        for file in diff.files:
            # 包含行内容、跳过原因和位置，避免树相同但差异解释已改变。
            digest.update(repr(asdict(file)).encode("utf-8", errors="backslashreplace"))

        async def advanced(limit: int, remaining: float, instruction_bytes: int):
            from reviewguard.context.advanced import collect_advanced
            from reviewguard.tools.registry import ToolExecutionError
            from reviewguard.tools.snapshot_files import query_snapshot

            assert diff.repository_root is not None
            try:
                prepared_input = await query_snapshot(
                    diff.repository_root,
                    lambda repo: collect_advanced(
                        repo, diff, limit, scanner_seconds=min(4, remaining / 3)
                    ),
                    timeout_seconds=max(0.001, remaining),
                )
            except (GitError, ToolExecutionError):
                raise ReviewStageError(
                    "context_capture_failed", "无法采集固定版本的高级上下文"
                ) from None
            context = prepared_input.manifest
            prompt_limit = context.reviewer_limit - instruction_bytes
            supplemental_reserve = min(prompt_limit // 3, 8192)
            try:
                prepared = _prepare_review_prompt(
                    prepared_input.diff, prompt_limit - supplemental_reserve
                )
            except ReviewStageError:
                prepared = _prepare_review_prompt(prepared_input.diff, prompt_limit)
            else:
                if prepared.payload is None or any(
                    not location.is_context
                    for location in prepared.payload.omitted_locations
                ):
                    prepared = _prepare_review_prompt(prepared_input.diff, prompt_limit)
            if prepared.payload is not None:
                prompt, context = prepared_input.add_to_prompt(
                    prepared.payload, prompt_limit
                )
                prepared = replace(prepared, payload=prompt)
            registry = ToolRegistry(permissions=permissions)
            registry.register(snapshot_diff_tool(prepared_input.diff))
            for tool in snapshot_file_tools(
                prepared_input.diff,
                diff.repository_root,
                allowed_paths=frozenset(
                    (side, file.path) for side, file in prepared_input.contents
                ),
            ):
                registry.register(tool)
            return prepared, registry, context

        async def extend(
            prompt: ReviewPrompt,
            tools: AgentTools,
            context: ContextManifest,
            limit: int,
            remaining: float,
        ) -> tuple[ReviewPrompt, ContextManifest]:
            assert extensions is not None and isinstance(tools, ToolRegistry)
            paths = tuple(
                sorted(
                    {
                        version.path
                        for file in diff.files
                        for version in (file.base, file.head)
                        if version is not None
                    }
                )
            )
            prompt, context = enrich(extensions, paths, prompt, context, limit)
            if extensions.enable_mcp:
                assert extensions.mcp is not None
                names, diagnostics = await discover(extensions.mcp, remaining)
                external_tools = []
                for name in names:
                    tool = readonly_tool(extensions.mcp, name)
                    tools.register(tool)
                    external_tools.append(
                        ExternalTool(
                            name=tool.name,
                            source=extensions.mcp.endpoint,
                            version=extensions.mcp.version,
                        )
                    )
                context = context.model_copy(
                    update={
                        "diagnostics": context.diagnostics + diagnostics,
                        "external_tools": tuple(external_tools),
                    }
                )
            return prompt, context

        return WorkflowInput(
            captured.snapshot,
            digest.hexdigest(),
            lambda limit: _prepare_review_prompt(diff, limit),
            lambda: build_review_tools(diff, permissions=permissions),
            advanced,
            extend if use_extensions else None,
            EXTENSION_INSTRUCTIONS if use_extensions else "",
        )

    async def generate(
        history: AgentHistory,
        tools: tuple[ToolDefinition, ...],
        model: str,
        max_output_tokens: int,
        remaining: float,
    ) -> ModelTurn:
        with _map_review_model_errors(classify_rate_limit=True):
            config = load_config(overrides=overrides)
            config = replace(
                config,
                timeout_seconds=min(config.timeout_seconds, max(remaining, 1e-9)),
            )
            return await generate_agent_turn(
                history,
                tools,
                config=config,
                model=model,
                max_output_tokens=max_output_tokens,
            )

    return WorkflowDependencies(
        capture,
        generate,
        _parse_review_findings,
        _locate_review_findings,
        is_cancelled,
        _normalize_review_findings,
    )


@contextmanager
def _map_review_model_errors(*, classify_rate_limit: bool = False) -> Iterator[None]:
    try:
        yield
    except ConfigError as error:
        raise ReviewStageError("model_configuration_invalid", str(error)) from None
    except LLMTimeoutError as error:
        raise ReviewStageError("model_timeout", str(error)) from None
    except LLMToolUnsupportedError as error:
        raise ReviewStageError("model_tools_unsupported", str(error)) from None
    except LLMRequestError as error:
        code = (
            "model_rate_limited"
            if classify_rate_limit and isinstance(error, LLMRateLimitError)
            else "model_request_failed"
        )
        raise ReviewStageError(code, str(error)) from None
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


def _capture_review_diff(
    directory: Path,
    request: ReviewRequest,
    remaining: float,
    *,
    fixed: ReviewSnapshot | None = None,
    cancel_event: Event | None = None,
) -> CapturedDiff[GitDiff]:
    try:
        repository = GitRepository(
            directory,
            total_timeout_seconds=remaining,
            cancel_event=cancel_event,
        )
        if fixed is not None and isinstance(fixed.head, CommitSnapshot):
            assert fixed.base_commit is not None
            diff = repository.capture_commits(fixed.base_commit, fixed.head.commit_id)
        else:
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
    file_changes: list[list[DiffLineLocation]] = []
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
        changes = []
        valid = True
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
                    valid &= location.is_context
                    omitted_changes |= not location.is_context
                    continue
                lines.append(DiffLine(location, text, has_newline=line.has_newline))
                if not location.is_context:
                    changes.append(location)
        if valid and changes:
            file_changes.append(changes)

    try:
        prompt = build_review_prompt(lines, max_input_bytes=max_input_bytes)
    except PromptBudgetError as error:
        raise ReviewStageError("input_budget_exhausted", str(error)) from None
    omission_detail = (
        f"。已跳过 {filtered_files} 个声明外部 Git 过滤器的文件"
        if filtered_files
        else ""
    )
    included = set(prompt.included_locations)
    coverage = DiffCoverage(
        included_files=sum(
            all(line in included for line in changes) for changes in file_changes
        ),
        total_files=len(diff.files),
    )
    if all(location.is_context for location in prompt.included_locations):
        return PreparedPrompt(
            None,
            omitted_changes=True,
            omission_detail=omission_detail,
            coverage=coverage,
        )
    omitted_changes |= any(
        not location.is_context for location in prompt.omitted_locations
    )
    return PreparedPrompt(
        prompt,
        omitted_changes=omitted_changes,
        omission_detail=omission_detail,
        coverage=coverage,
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

    normalized = _normalize_review_findings(findings, snapshot, prompt)
    return [entry.finding for entry in normalized.located], bool(
        normalized.unlocated_indices
    )


def _normalize_review_findings(
    findings: list[Finding], snapshot: ReviewSnapshot, prompt: ReviewPrompt
) -> NormalizedFindings:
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

    return normalize_findings(
        findings,
        snapshot=snapshot,
        diff_locations=diff_locations,
        changed_locations=changed_locations,
    )


def _report_usage(usage: TokenUsage | None) -> ReviewTokenUsage | None:
    if usage is None:
        return None
    return ReviewTokenUsage(
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        total_tokens=usage.total_tokens,
    )


def build_service(settings: "ServiceSettings") -> "ServiceResources":
    """Assemble API, PostgreSQL and Celery around the existing LangGraph review."""
    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
    from psycopg.conninfo import make_conninfo

    from reviewguard.api.service import ServiceAPI, create_app
    from reviewguard.integrations.github.service import GitHubApp
    from reviewguard.persistence.service import PostgresTasks
    from reviewguard.service_resources import ServiceResources
    from reviewguard.tools.github_snapshot import fetch_pull_snapshot
    from reviewguard.worker.celery_app import create_celery
    from reviewguard.worker.service import ReviewWorker
    from reviewguard.workflows.review import run_review_graph

    dsn = make_conninfo(settings.database_url, connect_timeout=5)
    tasks = PostgresTasks(dsn)
    github = GitHubApp(settings.app_id, settings.private_key, model=settings.model)

    def checkpointer() -> "AbstractAsyncContextManager[AsyncPostgresSaver]":
        return AsyncPostgresSaver.from_conn_string(
            dsn,
            serde=JsonPlusSerializer(
                allowed_json_modules=(), allowed_msgpack_modules=()
            ),
        )

    def migrate() -> None:
        async def migrate_graph() -> None:
            async with checkpointer() as saver:
                await saver.setup()

        tasks.migrate()
        asyncio.run(migrate_graph())

    def review(run: "TaskRun", token: str) -> ReviewReport:
        snapshot = run.task.snapshot

        async def execute() -> ReviewReport:
            with fetch_pull_snapshot(snapshot, token) as (directory, merge_base):
                dependencies = _workflow_dependencies(directory, None, run.is_cancelled)
                scope = f"github:{snapshot.installation_id}:{snapshot.repository_id}"
                request = ReviewRequest(
                    repository_id=scope,
                    source=CommitRange(
                        kind="commits", base=merge_base, head=snapshot.head_sha
                    ),
                )
                async with checkpointer() as saver:
                    config = {"configurable": {"thread_id": run.task.id.hex}}
                    existing = await saver.aget_tuple(config)
                    state = await run_review_graph(
                        saver,
                        dependencies,
                        request=request if existing is None else None,
                        run_id=run.task.id.hex,
                        repository_scope=scope,
                        model=snapshot.model,
                        budget=WorkflowBudget(
                            expires_at=time() + 60,
                            max_input_bytes=32 * 1024,
                            max_output_tokens=2048,
                        ),
                        verify_findings=True,
                    )
                assert state.report is not None
                return state.report

        return asyncio.run(execute())

    worker = ReviewWorker(
        tasks,
        github,
        review,
        frozenset(policy.scope for policy in settings.repositories),
        frozenset(policy.scope for policy in settings.repositories if policy.publish),
    )
    celery = create_celery(settings.broker_url, worker.process)

    def dispatch_one() -> bool:
        def send(task_id: "UUID") -> None:
            celery.send_task("reviewguard.review", args=[str(task_id)], retry=False)

        return tasks.dispatch_one(send)

    api = create_app(
        ServiceAPI(tasks, github, settings.repositories),
        webhook_secret=settings.webhook_secret,
    )
    return ServiceResources(api, celery, migrate, dispatch_one)
