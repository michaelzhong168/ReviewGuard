"""本地审查工作流的版本化检查点契约。"""

from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveInt,
    model_validator,
)

from reviewguard.schemas.agent import AgentHistory
from reviewguard.schemas.context import ContextManifest
from reviewguard.schemas.review import (
    Candidate,
    CandidateVerification,
    DiffCoverage,
    Finding,
    ReviewIssue,
    ReviewReport,
    ReviewRequest,
    ReviewSnapshot,
    ReviewStatus,
    ReviewTokenUsage,
    VerificationEvidence,
)

WorkflowNode = Literal[
    "prepare",
    "reserve_model",
    "model",
    "tool",
    "locate",
    "reserve_verification",
    "verify",
    "report",
]
WorkflowStop = Literal[
    "completed",
    "step_limit",
    "tool_call_limit",
    "context_limit",
    "timeout",
    "cancelled",
]
RunId = Annotated[str, Field(pattern=r"^[a-f0-9]{32}$")]


class _WorkflowContract(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
        hide_input_in_errors=True,
        allow_inf_nan=False,
    )


class WorkflowBudget(_WorkflowContract):
    """重启后仍适用的限额和绝对截止时间。"""

    expires_at: Annotated[float, Field(gt=0)]
    max_model_steps: PositiveInt = 6
    max_tool_calls: NonNegativeInt = 8
    max_context_bytes: PositiveInt = 128 * 1024
    max_verification_candidates: Annotated[int, Field(ge=0, le=32)] = 4
    max_input_bytes: PositiveInt
    max_output_tokens: PositiveInt


class WorkflowEvent(_WorkflowContract):
    """一次已完成的节点转换及当时的额度消耗。"""

    node: WorkflowNode
    elapsed_ms: NonNegativeInt
    model_steps: NonNegativeInt
    tool_calls: NonNegativeInt
    context_bytes: NonNegativeInt
    issue_code: str | None = None
    status: ReviewStatus | None = None


class WorkflowState(_WorkflowContract):
    """序列化运行输入与状态。运行资源由工作流环境提供。"""

    schema_version: Literal["1"]
    run_id: RunId
    repository_scope: str
    request: ReviewRequest
    model: str
    budget: WorkflowBudget
    snapshot: ReviewSnapshot | None = None
    diff_digest: str | None = None
    history: AgentHistory = Field(
        default_factory=lambda: AgentHistory(schema_version="1.0"), repr=False
    )
    model_steps: NonNegativeInt = 0
    tool_calls: NonNegativeInt = 0
    context_bytes: NonNegativeInt = 0
    retried_turn: bool = False
    retry_requested: bool = False
    stop_reason: WorkflowStop | None = None
    usage: ReviewTokenUsage | None = None
    coverage: DiffCoverage | None = None
    omitted_changes: bool = False
    omission_detail: str = ""
    findings: tuple[Finding, ...] = Field(default=(), repr=False)
    status: ReviewStatus | None = None
    issue: ReviewIssue | None = None
    report: ReviewReport | None = Field(default=None, repr=False)
    events: tuple[WorkflowEvent, ...] = ()
    verify_findings: bool = False
    advanced_context: bool = False
    compact_verification_context: bool = False
    context: ContextManifest | None = None
    candidates: tuple[Candidate, ...] = Field(default=(), repr=False)
    verification_results: tuple[CandidateVerification, ...] = Field(
        default=(), repr=False
    )
    pending_evidence: tuple[VerificationEvidence, ...] = Field(default=(), repr=False)
    verification_calls: NonNegativeInt = 0
    verification_usage: ReviewTokenUsage | None = None

    @model_validator(mode="after")
    def validate_saved_run(self) -> Self:
        """拒绝额度、快照身份或最终报告互相矛盾的状态。"""
        if (
            self.model_steps > self.budget.max_model_steps
            or self.tool_calls > self.budget.max_tool_calls
            or self.verification_calls
            > min(self.budget.max_verification_candidates, self.model_steps)
        ):
            raise ValueError("检查点的模型或工具计数超出原预算")
        if (self.snapshot is None) != (self.diff_digest is None):
            raise ValueError("检查点应同时保存快照和差异指纹")
        if len(self.verification_results) > len(self.candidates) or any(
            result.candidate != candidate
            for result, candidate in zip(
                self.verification_results, self.candidates, strict=False
            )
        ):
            raise ValueError("验证结果应按已保存的候选顺序记录")
        if self.report is not None and (
            self.report.run_id != self.run_id
            or self.report.request != self.request
            or self.report.snapshot != self.snapshot
            or self.report.status != self.status
            or self.report.issue != self.issue
            or self.report.findings != list(self.findings)
            or self.report.usage != self.usage
            or self.report.context != self.context
        ):
            raise ValueError("检查点和报告的运行状态不一致")
        return self
