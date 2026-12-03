"""经公开审查入口执行固定四组评测。"""

import hashlib
import os
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from time import monotonic_ns, time_ns
from uuid import uuid4

import httpx

from reviewguard.bootstrap import run_review, run_workflow_review
from reviewguard.config.settings import load_config
from reviewguard.evaluation.dataset import Dataset, checkout, load_dataset
from reviewguard.evaluation.replay import replay
from reviewguard.evaluation.results import (
    MODES,
    Artifact,
    Configuration,
    Position,
    Pricing,
    Trial,
    score,
)
from reviewguard.models.bailian import use_bailian_transport
from reviewguard.observability.langfuse import LangfuseExporter, Span
from reviewguard.observability.review import Call, collect_calls
from reviewguard.schemas.review import ReviewMode, ReviewReport, ReviewStatus
from reviewguard.schemas.workflow import WorkflowEvent
from reviewguard.workflows.review import WorkflowError

_PACKAGE = Path(__file__).resolve().parents[1]
_REPLAY_CONFIG = {
    "LLM_BASE_URL": "https://replay.example.invalid/v1",
    "DASHSCOPE_API_KEY": "offline",
}


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    for item in sorted(path.rglob("*.py")):
        digest.update(item.relative_to(path).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(item.read_bytes()).digest())
    return digest.hexdigest()


def _positions(report: ReviewReport) -> dict[str, tuple[Position, ...]]:
    cited = set()
    unlocated = []
    if report.verification is not None:
        for result in report.verification.results:
            finding = result.candidate.finding
            if result.cited_evidence_ids:
                cited.add((finding.location.model_dump_json(), finding.severity))
            if not result.candidate.located:
                unlocated.append(
                    Position(
                        location=finding.location,
                        severity=finding.severity,
                        cited=False,
                    )
                )
    findings, rejected = [], []
    for finding in report.findings:
        position = Position(
            location=finding.location,
            severity=finding.severity,
            cited=(finding.location.model_dump_json(), finding.severity) in cited,
        )
        (rejected if finding.verification == "rejected" else findings).append(position)
    return {
        "findings": tuple(findings),
        "rejected": tuple(rejected),
        "unlocated": tuple(unlocated),
    }


def _trace(
    exporter: LangfuseExporter,
    trial: Trial,
    config: Configuration,
    calls: list[Call],
    started: int,
    ended: int,
) -> bool:
    attributes = {
        "eval.mode": trial.mode,
        "eval.execution": config.execution,
        "eval.status": trial.status.value,
        "eval.repeat": trial.repeat,
        "eval.tool_calls": trial.tool_calls,
        "eval.tool_errors": trial.tool_errors,
    }
    if trial.usage is not None:
        attributes["eval.total_tokens"] = trial.usage.total_tokens
    children = [
        Span(
            f"review.{call.phase}",
            call.started_ns,
            call.ended_ns,
            {"call.failed": call.failed},
        )
        for call in calls
    ]
    # 节点只有耗时，没有绝对时刻。单独标注节点耗时，保留真实调用时序。
    children.extend(
        Span(
            f"graph.{event.node}",
            ended,
            ended,
            {
                "node.elapsed_ms": event.elapsed_ms,
                "node.model_steps": event.model_steps,
                "node.tool_calls": event.tool_calls,
            },
        )
        for event in trial.events
    )
    return exporter.publish(
        trial.run_id, Span("reviewguard.eval", started, ended, attributes), children
    )


def evaluate(
    dataset: Dataset,
    *,
    live: bool = False,
    model: str = "replay-v1",
    repetitions: int = 1,
    timeout_seconds: float = 30,
    pricing: Pricing | None = None,
    exporter: LangfuseExporter | None = None,
) -> Artifact:
    """执行固定矩阵，无网络替身和真实模型结果分别标注。"""
    if not live and dataset.digest != load_dataset().digest:
        raise ValueError("离线替身只覆盖随包冻结的基准样本")
    overrides = {} if live else dict(_REPLAY_CONFIG)
    overrides["REVIEWGUARD_TIMEOUT_SECONDS"] = str(timeout_seconds)
    backend = load_config(overrides=overrides).base_url
    if not backend:
        raise ValueError("真实评测需要 LLM_BASE_URL")
    config = Configuration(
        dataset_version=dataset.dataset_version,
        dataset_digest=dataset.digest,
        label_version=dataset.label_version,
        matching=dataset.matching,
        execution="live" if live else "offline",
        model=model,
        backend_digest=hashlib.sha256(backend.encode()).hexdigest(),
        prompt_digest=_digest(_PACKAGE / "prompts"),
        optimized_strategy="compact-verifier-v1",
        timeout_seconds=timeout_seconds,
        max_input_bytes=32 * 1024,
        max_output_tokens=2048,
        repetitions=repetitions,
        pricing=pricing,
    )
    limits = {
        "model": model,
        "overrides": overrides,
        "timeout_seconds": config.timeout_seconds,
        "max_input_bytes": config.max_input_bytes,
        "max_output_tokens": config.max_output_tokens,
    }
    implementation = _digest(_PACKAGE)
    trials = []
    for sample in dataset.samples:
        with checkout(sample) as (directory, request, changed_lines):
            for repeat in range(1, repetitions + 1):
                # 轮转顺序，减少冷启动对首组的影响。
                offset = (repeat - 1) % len(MODES)
                for mode in MODES[offset:] + MODES[:offset]:
                    events: list[WorkflowEvent] = []
                    started, clock = time_ns(), monotonic_ns()
                    report = None
                    with (
                        collect_calls() as calls,
                        (
                            nullcontext()
                            if live
                            else use_bailian_transport(replay(sample.id))
                        ),
                    ):
                        try:
                            if mode in ("verified", "optimized"):
                                report = run_workflow_review(
                                    directory,
                                    request,
                                    verify_findings=True,
                                    compact_verification_context=mode == "optimized",
                                    on_workflow_events=events.extend,
                                    **limits,
                                )
                            else:
                                report = run_review(
                                    directory,
                                    request,
                                    mode=ReviewMode.BASIC
                                    if mode == "baseline"
                                    else ReviewMode.AGENT,
                                    **limits,
                                )
                        except WorkflowError:
                            # 报告无法产生时仍保留该次尝试和全部参考标签。
                            pass
                    elapsed = monotonic_ns() - clock
                    tools = [call for call in calls if call.phase == "tool"]
                    trial = score(
                        Trial(
                            sample=sample.id,
                            mode=mode,
                            repeat=repeat,
                            base=sample.base_commit,
                            head=sample.head_commit,
                            changed_lines=changed_lines,
                            elapsed_ms=elapsed / 1_000_000,
                            run_id=report.run_id if report else uuid4().hex,
                            status=report.status if report else ReviewStatus.FAILED,
                            issue=(report.issue.code if report.issue else None)
                            if report
                            else "workflow_error",
                            usage=report.usage if report else None,
                            tool_calls=len(tools),
                            tool_errors=sum(call.failed for call in tools),
                            events=tuple(events),
                            **(_positions(report) if report else {}),
                        ),
                        sample.references,
                    )
                    if exporter is not None:
                        sent = _trace(
                            exporter, trial, config, calls, started, started + elapsed
                        )
                        trial = trial.model_copy(
                            update={"telemetry": "sent" if sent else "unavailable"}
                        )
                    trials.append(trial)
    return Artifact(
        implementation_digest=implementation, config=config, trials=tuple(trials)
    )


@contextmanager
def langfuse(enabled: bool) -> Iterator[LangfuseExporter | None]:
    """按显式选项装配可关闭的 Langfuse HTTP 客户端。"""
    if not enabled:
        yield None
        return
    values = [
        os.environ.get(name, "").strip()
        for name in (
            "LANGFUSE_BASE_URL",
            "LANGFUSE_PUBLIC_KEY",
            "LANGFUSE_SECRET_KEY",
        )
    ]
    if not all(values):
        raise ValueError("配置 Langfuse 需要地址、公钥和密钥")
    with httpx.Client(trust_env=False) as client:
        yield LangfuseExporter(
            client, base_url=values[0], public_key=values[1], secret_key=values[2]
        )
