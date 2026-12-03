"""执行一次基础审查，并记录各阶段的终止原因。"""

from collections.abc import Callable
from dataclasses import dataclass, field
from math import isfinite
from time import monotonic
from uuid import uuid4

from reviewguard.schemas.review import (
    DiffCoverage,
    ExplorationDetails,
    Finding,
    ReviewIssue,
    ReviewReport,
    ReviewRequest,
    ReviewSnapshot,
    ReviewStatus,
    ReviewTokenUsage,
)


@dataclass(frozen=True)
class CapturedDiff[T]:
    """固定快照与交给提示构建器的变更。None 表示空 Diff。"""

    snapshot: ReviewSnapshot
    changes: T | None = field(repr=False)


@dataclass(frozen=True)
class PreparedPrompt[T]:
    """提示构建结果。没有可发送的变更时 payload 为 None。"""

    payload: T | None = field(repr=False)
    omitted_changes: bool = False
    omission_detail: str = ""
    coverage: DiffCoverage | None = None


@dataclass(frozen=True)
class ReviewModelResult:
    """模型文本及实际用量。"""

    text: str = field(repr=False)
    usage: ReviewTokenUsage | None = None
    findings: tuple[Finding, ...] | None = field(default=None, repr=False)
    exploration: ExplorationDetails | None = None


class ReviewStageError(RuntimeError):
    """依赖提供的可报告失败。原因码和消息必须可公开。"""

    def __init__(
        self, code: str, message: str, *, usage: ReviewTokenUsage | None = None
    ) -> None:
        super().__init__(message)
        self.code = code
        self.usage = usage


class _ReviewStopped(Exception):
    def __init__(self, status: ReviewStatus, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code


def run_once[Changes, Prompt](
    request: ReviewRequest,
    *,
    capture: Callable[[ReviewRequest, float], CapturedDiff[Changes]],
    build_prompt: Callable[[Changes], PreparedPrompt[Prompt]],
    generate: Callable[[Prompt, float], ReviewModelResult],
    parse: Callable[[str], list[Finding]],
    locate: Callable[
        [list[Finding], ReviewSnapshot, Prompt], tuple[list[Finding], bool]
    ]
    | None = None,
    timeout_seconds: float = 30,
    is_cancelled: Callable[[], bool] | None = None,
) -> ReviewReport:
    """返回一次审查的报告，模型阶段由注入的执行函数负责。

    采集和模型接收整次运行的剩余秒数。同步依赖负责各自的 I/O 超时，
    取消在各阶段边界检查。已知依赖错误通过 ReviewStageError 报告，
    其他异常传播给调用方。
    可选的定位阶段返回已定位发现，及是否有发现因无法定位而被舍弃。
    """
    if not isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("审查超时必须为有限正数")

    deadline = monotonic() + timeout_seconds
    run_id = uuid4().hex
    snapshot = None
    usage = None
    coverage = None
    exploration = None
    stage = "capture"

    def remaining_seconds() -> float:
        if is_cancelled is not None and is_cancelled():
            raise _ReviewStopped(ReviewStatus.CANCELLED, "cancelled", "审查已取消")
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise _ReviewStopped(ReviewStatus.FAILED, "deadline_exceeded", "审查已到期")
        return remaining

    def report(
        status: ReviewStatus,
        findings: list[Finding] | None = None,
        issue: ReviewIssue | None = None,
    ) -> ReviewReport:
        return ReviewReport(
            schema_version="1.0",
            run_id=run_id,
            request=request,
            snapshot=snapshot,
            usage=usage,
            coverage=coverage
            if status == ReviewStatus.PARTIAL or exploration
            else None,
            exploration=exploration,
            status=status,
            findings=findings if findings is not None else [],
            issue=issue,
        )

    unlocated_findings = False
    try:
        captured = capture(request, remaining_seconds())
        snapshot = captured.snapshot
        remaining_seconds()
        if captured.changes is None:
            return report(ReviewStatus.EMPTY_DIFF)

        stage = "prompt"
        prompt = build_prompt(captured.changes)
        coverage = prompt.coverage
        remaining = remaining_seconds()
        if prompt.payload is None:
            return report(
                ReviewStatus.PARTIAL,
                issue=ReviewIssue(
                    stage="prompt",
                    code="no_reviewable_changes",
                    message="差异中没有可纳入本次审查的文本变更"
                    + prompt.omission_detail,
                ),
            )

        stage = "model"
        result = generate(prompt.payload, remaining)
        usage = result.usage
        exploration = result.exploration
        if exploration is not None and exploration.stop_reason != "completed":
            reason = exploration.stop_reason
            return report(
                ReviewStatus.CANCELLED
                if reason == "cancelled"
                else ReviewStatus.PARTIAL,
                issue=ReviewIssue(
                    stage="exploration",
                    code=f"agent_{reason}",
                    message="探索提前停止，尚未取得完整审查结果",
                ),
            )
        remaining_seconds()

        stage = "parse"
        findings = (
            parse(result.text) if result.findings is None else list(result.findings)
        )
        remaining_seconds()
        if locate is not None:
            stage = "locate"
            findings, unlocated_findings = locate(
                findings, captured.snapshot, prompt.payload
            )
            remaining_seconds()
    except ReviewStageError as error:
        if error.usage is not None:
            usage = error.usage
        issue = ReviewIssue(stage=stage, code=error.code, message=str(error))
        return report(ReviewStatus.FAILED, issue=issue)
    except _ReviewStopped as stop:
        issue = ReviewIssue(stage=stage, code=stop.code, message=str(stop))
        return report(stop.status, issue=issue)

    issue = review_completion_issue(
        unlocated_findings=unlocated_findings,
        omitted_changes=prompt.omitted_changes,
        omission_detail=prompt.omission_detail,
        exploration=exploration,
    )
    return report(
        ReviewStatus.COMPLETED if issue is None else ReviewStatus.PARTIAL,
        findings,
        issue,
    )


def review_completion_issue(
    *,
    unlocated_findings: bool,
    omitted_changes: bool,
    omission_detail: str,
    exploration: ExplorationDetails | None,
) -> ReviewIssue | None:
    """检查正常完成的审查是否因覆盖或工具限制只能交付部分发现。"""
    if unlocated_findings:
        message = "部分发现无法定位到已审查的变更行"
        if omitted_changes:
            message += "，且部分变更未纳入审查输入" + omission_detail
        return ReviewIssue(
            stage="locate", code="finding_location_invalid", message=message
        )
    if omitted_changes:
        return ReviewIssue(
            stage="prompt",
            code="input_coverage_limited",
            message="部分变更未纳入审查输入" + omission_detail,
        )
    if exploration is not None and (
        exploration.tool_errors or exploration.truncated_results
    ):
        return ReviewIssue(
            stage="exploration",
            code="tool_results_limited",
            message="部分工具调用失败或结果被截断",
        )
    return None
