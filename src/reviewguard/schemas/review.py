"""审查请求、发现与版本化报告的领域契约。"""

from enum import StrEnum
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveInt,
    SerializerFunctionWrapHandler,
    StringConstraints,
    field_validator,
    model_serializer,
    model_validator,
)

from reviewguard.schemas.context import ContextManifest

NonBlankText = Annotated[str, StringConstraints(pattern=r"\S")]
CommitId = Annotated[str, StringConstraints(pattern=r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")]


class ReviewInput(BaseModel):
    """接收原始 diff 文本，空字符串表示没有变更。"""

    model_config = ConfigDict(strict=True, extra="forbid")

    diff: str


class ReviewOutput(BaseModel):
    """返回审查发现的文本列表，空列表表示没有发现。"""

    model_config = ConfigDict(strict=True, extra="forbid")

    findings: list[NonBlankText]


class _ReviewContract(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class StagedChanges(_ReviewContract):
    """请求比较 HEAD 与暂存区。"""

    kind: Literal["staged"]


class UnstagedChanges(_ReviewContract):
    """请求比较暂存区与工作区中的已跟踪文件。"""

    kind: Literal["unstaged"]


class CommitRange(_ReviewContract):
    """请求比较两个显式 Git 引用，由采集端解析为提交。"""

    kind: Literal["commits"]
    base: NonBlankText
    head: NonBlankText


class BranchComparison(_ReviewContract):
    """请求比较指定引用与当前 HEAD 的共同祖先及 HEAD。"""

    kind: Literal["branch"]
    base: NonBlankText


ReviewSource = Annotated[
    StagedChanges | UnstagedChanges | CommitRange | BranchComparison,
    Field(discriminator="kind"),
]


class ReviewRequest(_ReviewContract):
    """指定调用方提供的仓库标识与待审查变更源。"""

    repository_id: NonBlankText
    source: ReviewSource


class CommitSnapshot(_ReviewContract):
    """由完整的 Git SHA-1 或 SHA-256 对象 ID 标识的提交。"""

    kind: Literal["commit"]
    commit_id: CommitId


class IndexSnapshot(_ReviewContract):
    """由采集端赋予稳定标识的已捕获暂存区内容。"""

    kind: Literal["index"]
    snapshot_id: NonBlankText


class WorktreeSnapshot(_ReviewContract):
    """由采集端赋予稳定标识的已捕获工作区内容。"""

    kind: Literal["worktree"]
    snapshot_id: NonBlankText


class ReviewSnapshot(_ReviewContract):
    """记录实际比较的基准版本和目标版本。"""

    base_commit: CommitId | None
    base_index: IndexSnapshot | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    head: Annotated[
        CommitSnapshot | IndexSnapshot | WorktreeSnapshot, Field(discriminator="kind")
    ]

    @model_validator(mode="after")
    def validate_base(self) -> Self:
        """工作区目标使用暂存区基准，其余目标使用提交基准。"""
        if self.head.kind == "worktree":
            if self.base_index is None or self.base_commit is not None:
                raise ValueError("工作区快照必须使用暂存区作为基准")
        elif self.base_commit is None or self.base_index is not None:
            raise ValueError("暂存区或提交快照必须使用提交作为基准")
        return self


class DiffSide(StrEnum):
    """发现位置使用的文件版本。"""

    BASE = "base"
    HEAD = "head"


class Severity(StrEnum):
    """从紧急阻塞到低影响的发现严重度。"""

    P0 = "P0"
    P1 = "P1"
    P2 = "P2"
    P3 = "P3"


class VerificationStatus(StrEnum):
    """独立复核对发现给出的结论。"""

    UNVERIFIED = "unverified"
    CONFIRMED = "confirmed"
    REJECTED = "rejected"


class FindingLocation(_ReviewContract):
    """记录相对仓库的 Git 路径及对应 Diff 侧的一基闭区间。"""

    path: NonBlankText
    side: DiffSide
    start_line: PositiveInt
    end_line: PositiveInt

    @field_validator("path")
    @classmethod
    def validate_path(cls, path: str) -> str:
        """校验 Git 路径分段，保留原始文件名。"""
        if "\0" in path or any(part in {"", ".", ".."} for part in path.split("/")):
            raise ValueError("发现路径必须是仓库相对 Git 路径")
        return path

    @model_validator(mode="after")
    def validate_line_range(self) -> Self:
        """结束行必须大于或等于起始行。"""
        if self.end_line < self.start_line:
            raise ValueError("发现结束行不能早于起始行")
        return self


class Finding(_ReviewContract):
    """结构化审查发现，独立验证前默认为待复核。"""

    severity: Severity
    title: NonBlankText
    description: NonBlankText
    location: FindingLocation
    verification: VerificationStatus = VerificationStatus.UNVERIFIED
    trigger: NonBlankText | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    impact: NonBlankText | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class Verdict(StrEnum):
    """候选证据支持度。"""

    CONFIRMED = "confirmed"
    REJECTED = "rejected"
    INSUFFICIENT = "insufficient"


class VerificationRunStatus(StrEnum):
    """独立验证步骤的执行状态。"""

    COMPLETED = "completed"
    SKIPPED = "skipped"
    FAILED = "failed"


class Candidate(_ReviewContract):
    """保留 Reviewer 原始候选及其位置检查结果。"""

    candidate_id: NonBlankText
    finding: Finding
    located: bool


class VerificationEvidence(_ReviewContract):
    """固定快照提供的闭区间原文，版本与侧别随报告保存。"""

    evidence_id: NonBlankText
    repository_id: NonBlankText
    snapshot_id: NonBlankText
    location: FindingLocation
    snippet: str = Field(repr=False)


class CandidateVerification(_ReviewContract):
    """分开保存执行状态、证据、判定与可读理由。"""

    candidate: Candidate
    status: VerificationRunStatus
    reason: NonBlankText
    verdict: Verdict | None = None
    evidence: tuple[VerificationEvidence, ...] = ()
    cited_evidence_ids: tuple[NonBlankText, ...] = ()

    @model_validator(mode="after")
    def validate_verdict(self) -> Self:
        """只接受来自实际证据集合的引用。"""
        ids = {item.evidence_id for item in self.evidence}
        if (
            not set(self.cited_evidence_ids) <= ids
            or len(set(self.cited_evidence_ids)) != len(self.cited_evidence_ids)
            or len(ids) != len(self.evidence)
            or (self.status == VerificationRunStatus.COMPLETED)
            != (self.verdict is not None)
            or (self.verdict is None and self.cited_evidence_ids)
            or (
                self.verdict in {Verdict.CONFIRMED, Verdict.REJECTED}
                and (not self.candidate.located or not self.cited_evidence_ids)
            )
        ):
            raise ValueError("验证判定、执行状态或证据引用无效")
        return self


class ReviewStatus(StrEnum):
    """整次审查的结束状态。"""

    COMPLETED = "completed"
    EMPTY_DIFF = "empty_diff"
    PARTIAL = "partial"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ReviewIssue(_ReviewContract):
    """记录中断阶段、稳定原因码和可公开展示的提示。"""

    stage: NonBlankText
    code: NonBlankText
    message: NonBlankText


class ReviewTokenUsage(_ReviewContract):
    """模型服务实际报告的 Token 数。"""

    input_tokens: NonNegativeInt
    output_tokens: NonNegativeInt
    total_tokens: NonNegativeInt


class VerificationDetails(_ReviewContract):
    """按验证优先级保存原候选和处置，记录单独的调用用量。"""

    results: tuple[CandidateVerification, ...]
    max_candidates: NonNegativeInt
    model_calls: NonNegativeInt
    usage: ReviewTokenUsage | None = None


class ReviewMode(StrEnum):
    """本地审查的执行方式。"""

    BASIC = "basic"
    AGENT = "agent"
    WORKFLOW = "workflow"
    VERIFIED = "verified"


class DiffCoverage(_ReviewContract):
    """初始提示完整纳入的变更文件数。"""

    included_files: NonNegativeInt
    total_files: PositiveInt

    @model_validator(mode="after")
    def validate_count(self) -> Self:
        """完整纳入的文件数不能超过差异文件总数。"""
        if self.included_files > self.total_files:
            raise ValueError("覆盖文件数不能超过变更文件总数")
        return self


class ExplorationEvidence(_ReviewContract):
    """本次工具实际返回的行，侧别引用报告中的固定快照。"""

    tool: Literal["read_file", "search_code", "find_symbol"]
    location: FindingLocation


class ExplorationDetails(_ReviewContract):
    """探索终态、运行额度消耗和可追溯的工具证据。"""

    stop_reason: Literal[
        "completed",
        "step_limit",
        "tool_call_limit",
        "context_limit",
        "timeout",
        "cancelled",
    ]
    model_steps: NonNegativeInt
    tool_calls: NonNegativeInt
    context_bytes: NonNegativeInt
    tool_errors: NonNegativeInt
    truncated_results: NonNegativeInt
    evidence: list[ExplorationEvidence]


class ReviewReport(_ReviewContract):
    """记录一次审查的请求、固定版本与终态。JSON 必须显式声明版本。"""

    schema_version: Literal["1.0"]
    run_id: NonBlankText
    request: ReviewRequest
    status: ReviewStatus
    snapshot: ReviewSnapshot | None = None
    findings: list[Finding]
    issue: ReviewIssue | None = None
    usage: ReviewTokenUsage | None = None
    coverage: DiffCoverage | None = None
    exploration: ExplorationDetails | None = None
    verification: VerificationDetails | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    context: ContextManifest | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @model_serializer(mode="wrap")
    def _serialize_report(self, serialize: SerializerFunctionWrapHandler):
        """沿用 v1.0 对缺少用量的报告的序列化形式。"""
        fields = serialize(self)
        if self.usage is None:
            fields.pop("usage", None)
        if self.coverage is None:
            fields.pop("coverage", None)
        if self.exploration is None:
            fields.pop("exploration", None)
        return fields

    @model_validator(mode="after")
    def validate_outcome(self) -> Self:
        """保证状态与快照、发现和原因一致。"""
        if self.snapshot is not None:
            target_kind = {
                "staged": "index",
                "unstaged": "worktree",
                "branch": "commit",
                "commits": "commit",
            }[self.request.source.kind]
            if self.snapshot.head.kind != target_kind:
                raise ValueError("审查来源与目标快照类型不一致")

        if (
            self.status in {ReviewStatus.EMPTY_DIFF, ReviewStatus.FAILED}
            and self.findings
        ):
            raise ValueError("空差异或失败的审查不能包含发现")

        if self.snapshot is None and (
            self.findings
            or self.status
            in {ReviewStatus.COMPLETED, ReviewStatus.EMPTY_DIFF, ReviewStatus.PARTIAL}
        ):
            raise ValueError("该审查结果必须关联已固定的快照")

        needs_issue = self.status in {
            ReviewStatus.PARTIAL,
            ReviewStatus.FAILED,
            ReviewStatus.CANCELLED,
        }
        if needs_issue != (self.issue is not None):
            raise ValueError(
                "部分完成、失败或取消的审查必须提供原因，其他结果不得携带中断原因"
            )
        if self.verification is not None:
            self._validate_verification()
        return self

    def _validate_verification(self) -> None:
        assert self.verification is not None
        results = self.verification.results
        ids = {result.candidate.candidate_id for result in results}
        if (
            len(ids) != len(results)
            or self.verification.model_calls > self.verification.max_candidates
        ):
            raise ValueError("验证候选身份或调用数不一致")
        if results and self.snapshot is None:
            raise ValueError("验证结果必须关联固定快照")
        if self.snapshot is None:
            return
        head = self.snapshot.head
        head_id = head.commit_id if head.kind == "commit" else head.snapshot_id
        base_id = self.snapshot.base_commit
        if self.snapshot.base_index is not None:
            base_id = self.snapshot.base_index.snapshot_id
        for result in results:
            for evidence in result.evidence:
                expected = (
                    head_id if evidence.location.side == DiffSide.HEAD else base_id
                )
                if (
                    evidence.snapshot_id != expected
                    or evidence.repository_id != self.request.repository_id
                ):
                    raise ValueError("证据与报告的仓库或固定版本不一致")
