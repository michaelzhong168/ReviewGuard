"""评测产物、指标、版本对照与回归判断。"""

from collections import Counter
from decimal import Decimal
from math import ceil
from typing import Literal, Self

from pydantic import Field, NonNegativeInt, PositiveInt, model_validator

from reviewguard.evaluation.dataset import Commit, Contract, Identifier, Reference
from reviewguard.schemas.review import (
    FindingLocation,
    ReviewStatus,
    ReviewTokenUsage,
    Severity,
)
from reviewguard.schemas.workflow import WorkflowEvent

Mode = Literal["baseline", "agentic", "verified", "optimized"]
MODES = ("baseline", "agentic", "verified", "optimized")


class Pricing(Contract):
    """按百万 Token 的可选人工价格快照。"""

    source: str = Field(min_length=1)
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    input_per_million: Decimal = Field(ge=0, allow_inf_nan=False)
    output_per_million: Decimal = Field(ge=0, allow_inf_nan=False)


class Configuration(Contract):
    """在四种模式和重复运行之间固定的输入。"""

    dataset_version: Identifier
    dataset_digest: str
    label_version: Identifier
    matching: Literal["exact-location-and-severity-v1"]
    execution: Literal["offline", "live"]
    model: str = Field(min_length=1)
    backend_digest: str
    prompt_digest: str
    optimized_strategy: Literal["compact-verifier-v1"]
    timeout_seconds: float = Field(gt=0, allow_inf_nan=False)
    max_input_bytes: PositiveInt
    max_output_tokens: PositiveInt
    repetitions: PositiveInt
    pricing: Pricing | None


class Position(Contract):
    """评测归因所需的结构化位置，省略候选正文。"""

    location: FindingLocation
    severity: Severity
    cited: bool


class Trial(Contract):
    """每个样本与模式的最小可复核记录。"""

    sample: Identifier
    repeat: PositiveInt
    mode: Mode
    base: Commit
    head: Commit
    changed_lines: PositiveInt
    run_id: str
    status: ReviewStatus
    issue: str | None = None
    elapsed_ms: float = Field(ge=0, allow_inf_nan=False)
    usage: ReviewTokenUsage | None = None
    tool_calls: NonNegativeInt = 0
    tool_errors: NonNegativeInt = 0
    findings: tuple[Position, ...] = ()
    rejected: tuple[Position, ...] = ()
    unlocated: tuple[Position, ...] = ()
    matched: tuple[Identifier, ...] = ()
    missed: tuple[Identifier, ...] = ()
    false_positives: tuple[Position, ...] = ()
    located_at_reference: NonNegativeInt = 0
    location_errors: tuple[Position, ...] = ()
    severity_errors: tuple[Position, ...] = ()
    events: tuple[WorkflowEvent, ...] = ()
    telemetry: Literal["disabled", "sent", "unavailable"] = "disabled"


class Artifact(Contract):
    """用独立的版本标识序列化结果和比较输入。"""

    schema_version: Literal["1.0"] = "1.0"
    implementation_digest: str
    config: Configuration
    trials: tuple[Trial, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def complete_matrix(self) -> Self:
        """拒绝缺少样本、模式或重复次数的比较矩阵。"""
        keys = {(t.sample, t.repeat, t.mode) for t in self.trials}
        expected = {
            (sample, repeat, mode)
            for sample in {t.sample for t in self.trials}
            for repeat in range(1, self.config.repetitions + 1)
            for mode in MODES
        }
        if len(keys) != len(self.trials) or keys != expected:
            raise ValueError("评测矩阵存在重复或缺失")
        for sample in {t.sample for t in self.trials}:
            if (
                len(
                    {
                        (t.base, t.head, t.changed_lines)
                        for t in self.trials
                        if t.sample == sample
                    }
                )
                != 1
            ):
                raise ValueError("同一样本的快照不一致")
        return self


def score(trial: Trial, references: tuple[Reference, ...]) -> Trial:
    """一对一匹配精确位置及严重度，重复发现额外计为误报。"""
    remaining = {ref.id: ref for ref in references}
    matched = []
    false_positives = []
    location_errors = []
    severity_errors = []
    for position in trial.findings:
        match = next(
            (
                ref.id
                for ref in remaining.values()
                if ref.location == position.location
                and ref.severity == position.severity
            ),
            None,
        )
        if match is not None:
            matched.append(match)
            del remaining[match]
            continue
        false_positives.append(position)
        if any(
            ref.location == position.location and ref.severity != position.severity
            for ref in references
        ):
            severity_errors.append(position)
        elif any(
            ref.location.path == position.location.path
            and ref.location.side == position.location.side
            and ref.location != position.location
            for ref in references
        ):
            location_errors.append(position)
    reference_locations = {ref.location.model_dump_json() for ref in references}
    return trial.model_copy(
        update={
            "located_at_reference": sum(
                pos.location.model_dump_json() in reference_locations
                for pos in trial.findings
            ),
            "matched": tuple(matched),
            "missed": tuple(remaining),
            "false_positives": tuple(false_positives),
            "location_errors": tuple(location_errors),
            "severity_errors": tuple(severity_errors),
        }
    )


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _percentile(values: list[float], fraction: float) -> float | None:
    return sorted(values)[ceil(len(values) * fraction) - 1] if values else None


def summarize(artifact: Artifact) -> dict[str, dict]:
    """按模式聚合全部尝试，空分母和缺失用量保持未知。"""
    result = {}
    for mode in MODES:
        trials = [t for t in artifact.trials if t.mode == mode]
        tp = sum(len(t.matched) for t in trials)
        fp = sum(len(t.false_positives) for t in trials)
        fn = sum(len(t.missed) for t in trials)
        findings = [item for t in trials for item in t.findings]
        known = [t.usage for t in trials if t.usage is not None]
        tools = sum(t.tool_calls for t in trials)
        successful_tools = tools - sum(t.tool_errors for t in trials)
        tokens = sum(usage.total_tokens for usage in known)
        statuses = Counter(t.status.value for t in trials)
        pricing = artifact.config.pricing
        cost = None
        if pricing is not None and known and artifact.config.execution == "live":
            cost = str(
                (
                    sum(usage.input_tokens for usage in known)
                    * pricing.input_per_million
                    + sum(usage.output_tokens for usage in known)
                    * pricing.output_per_million
                )
                / 1_000_000
            )
        result[mode] = {
            "runs": len(trials),
            "statuses": dict(statuses),
            "failure_rate": _ratio(
                sum(statuses[s] for s in ("failed", "cancelled")), len(trials)
            ),
            "partial_rate": _ratio(statuses["partial"], len(trials)),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": _ratio(tp, tp + fp),
            "recall": _ratio(tp, tp + fn),
            "line_accuracy": _ratio(
                sum(t.located_at_reference for t in trials),
                len(findings) + sum(len(t.unlocated) for t in trials),
            ),
            "cited_evidence_coverage": _ratio(
                sum(item.cited for item in findings), len(findings)
            ),
            "tool_success_rate": _ratio(successful_tools, tools),
            "tool_calls": tools,
            "p50_ms": _percentile([t.elapsed_ms for t in trials], 0.5),
            "p95_ms": _percentile([t.elapsed_ms for t in trials], 0.95),
            "p95_ms_by_size": {
                label: _percentile(
                    [t.elapsed_ms for t in trials if low <= t.changed_lines <= high],
                    0.95,
                )
                for label, low, high in (
                    ("1-20", 1, 20),
                    ("21-100", 21, 100),
                    ("101+", 101, float("inf")),
                )
            },
            "known_total_tokens": tokens if known else None,
            "missing_usage": len(trials) - len(known),
            "known_estimated_cost": cost,
            "currency": pricing.currency if cost is not None else None,
            "unstable_samples": [
                sample
                for sample in sorted({t.sample for t in trials})
                if len(
                    {
                        (
                            t.status,
                            t.matched,
                            t.missed,
                            tuple(
                                sorted(item.model_dump_json() for item in t.findings)
                            ),
                        )
                        for t in trials
                        if t.sample == sample
                    }
                )
                > 1
            ],
        }
    return result


_GATE_FIELDS = (
    "tp",
    "fp",
    "fn",
    "statuses",
    "missing_usage",
    "known_total_tokens",
    "tool_success_rate",
    "line_accuracy",
    "cited_evidence_coverage",
)


def compare(
    baseline: Artifact, candidate: Artifact, *, gate: bool = False
) -> list[str]:
    """拒绝异质样本和配置，对离线基线检查可重复的质量字段。"""
    if baseline.config != candidate.config:
        raise ValueError("对照的模型、提示、预算、样本或运行配置不一致")
    if gate and candidate.config.execution != "offline":
        raise ValueError("回归门槛需要离线结果")

    def inputs(artifact: Artifact) -> set[tuple]:
        return {
            (t.sample, t.repeat, t.mode, t.base, t.head, t.changed_lines)
            for t in artifact.trials
        }

    if inputs(baseline) != inputs(candidate):
        raise ValueError("对照缺少样本或固定提交不一致")
    before, after = summarize(baseline), summarize(candidate)
    changes = [
        f"{mode}.{field}"
        for mode in MODES
        for field in _GATE_FIELDS
        if before[mode][field] != after[mode][field]
    ]
    if gate:

        def outcomes(artifact: Artifact) -> dict:
            return {
                (t.sample, t.repeat, t.mode): (
                    t.status,
                    t.issue,
                    t.matched,
                    t.missed,
                    t.false_positives,
                    t.findings,
                    t.rejected,
                    t.unlocated,
                    t.usage,
                    t.tool_calls,
                    t.tool_errors,
                )
                for t in artifact.trials
            }

        old, new = outcomes(baseline), outcomes(candidate)
        changes.extend(
            f"{mode}/{sample}/{repeat}"
            for sample, repeat, mode in sorted(old)
            if old[sample, repeat, mode] != new[sample, repeat, mode]
        )
    return changes
