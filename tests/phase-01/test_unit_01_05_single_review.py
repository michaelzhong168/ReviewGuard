"""从单次审查入口通过受控依赖验收报告及运行预算。"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from reviewguard.review.single import (
    CapturedDiff,
    PreparedPrompt,
    ReviewModelResult,
    ReviewStageError,
    run_once,
)
from reviewguard.schemas.review import (
    CommitRange,
    CommitSnapshot,
    DiffSide,
    Finding,
    FindingLocation,
    ReviewReport,
    ReviewRequest,
    ReviewSnapshot,
    ReviewStatus,
    ReviewTokenUsage,
    Severity,
)

REQUEST = ReviewRequest(
    repository_id="example",
    source=CommitRange(kind="commits", base="main", head="feature"),
)
SNAPSHOT = ReviewSnapshot(
    base_commit="a" * 40,
    head=CommitSnapshot(kind="commit", commit_id="b" * 40),
)
USAGE = ReviewTokenUsage(input_tokens=15, output_tokens=3, total_tokens=18)
FINDING = Finding(
    severity=Severity.P2,
    title="状态未更新",
    description="完成后仍显示加载中",
    location=FindingLocation(
        path="sample.txt", side=DiffSide.HEAD, start_line=1, end_line=1
    ),
)


@pytest.fixture
def stages() -> Mock:
    dependencies = Mock()
    dependencies.capture.return_value = CapturedDiff(SNAPSHOT, b"synthetic diff")
    dependencies.build_prompt.return_value = PreparedPrompt("synthetic prompt")
    dependencies.generate.return_value = ReviewModelResult("synthetic reply", USAGE)
    dependencies.parse.return_value = [FINDING]
    return dependencies


def review(stages: Mock, **options) -> ReviewReport:
    return run_once(
        REQUEST,
        capture=stages.capture,
        build_prompt=stages.build_prompt,
        generate=stages.generate,
        parse=stages.parse,
        **options,
    )


def test_single_call_returns_findings_and_actual_usage(
    stages: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 接通各阶段的替身，核对一轮模型调用可返回发现和实际用量。
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr("reviewguard.review.single.monotonic", lambda: clock.now)

    def capture(request: ReviewRequest, remaining: float) -> CapturedDiff[bytes]:
        assert request == REQUEST
        assert remaining == 5
        clock.now += 2
        return CapturedDiff(SNAPSHOT, b"synthetic diff")

    def build_prompt(changes: bytes) -> PreparedPrompt[str]:
        assert changes == b"synthetic diff"
        clock.now += 1
        return PreparedPrompt("synthetic prompt")

    stages.capture.side_effect = capture
    stages.build_prompt.side_effect = build_prompt
    report = review(stages, timeout_seconds=5)

    assert report.status == ReviewStatus.COMPLETED
    assert report.snapshot == SNAPSHOT
    assert report.findings == [FINDING]
    assert report.usage == USAGE
    assert report.issue is None
    assert ReviewReport.model_validate_json(report.model_dump_json()) == report
    stages.generate.assert_called_once_with("synthetic prompt", 2)
    stages.parse.assert_called_once_with("synthetic reply")


def test_empty_diff_skips_prompt_model_and_parser(stages: Mock) -> None:
    # 让 Git 返回空差异，确认构建提示、调用模型和解析三个阶段都被跳过。
    stages.capture.return_value = CapturedDiff(SNAPSHOT, None)

    report = review(stages)

    assert report.status == ReviewStatus.EMPTY_DIFF
    assert report.snapshot == SNAPSHOT
    assert report.usage is None
    assert not report.findings
    stages.build_prompt.assert_not_called()
    stages.generate.assert_not_called()
    stages.parse.assert_not_called()


def test_completed_review_can_have_no_findings_and_zero_usage(stages: Mock) -> None:
    # 令解析结果为空、用量为零，核对审查状态仍为已完成。
    stages.parse.return_value = []
    zero = ReviewTokenUsage(input_tokens=0, output_tokens=0, total_tokens=0)
    stages.generate.return_value = ReviewModelResult('{"findings":[]}', zero)

    report = review(stages)

    assert report.status == ReviewStatus.COMPLETED
    assert not report.findings
    assert report.usage == zero
    assert report.issue is None
    assert report.model_dump()["usage"] == zero.model_dump()


def test_prompt_omissions_report_partial_coverage(stages: Mock) -> None:
    # 模拟提示裁剪，确认报告保留已审查结果并标记覆盖不完整。
    stages.build_prompt.return_value = PreparedPrompt("partial", omitted_changes=True)

    report = review(stages)

    assert report.status == ReviewStatus.PARTIAL
    assert report.findings == [FINDING]
    assert report.usage == USAGE
    assert report.issue is not None
    assert (report.issue.stage, report.issue.code) == (
        "prompt",
        "input_coverage_limited",
    )


@pytest.mark.parametrize(
    ("stage", "dependency", "code", "expected_usage"),
    [
        ("capture", "capture", "git_reference_invalid", None),
        ("prompt", "build_prompt", "input_budget_exhausted", None),
        ("model", "generate", "model_request_failed", None),
        ("model", "generate", "model_response_invalid", USAGE),
        ("parse", "parse", "output_invalid", USAGE),
    ],
)
def test_stage_failure_records_reason_and_preserves_usage(
    stages: Mock,
    stage: str,
    dependency: str,
    code: str,
    expected_usage: ReviewTokenUsage | None,
) -> None:
    # 让指定阶段失败，核对报告指出失败来源并保留已记录的用量。
    failing = getattr(stages, dependency)
    failing.side_effect = ReviewStageError(
        code,
        "合成故障",
        usage=expected_usage if dependency == "generate" else None,
    )

    report = review(stages)

    assert report.status == ReviewStatus.FAILED
    assert report.snapshot == (None if stage == "capture" else SNAPSHOT)
    assert report.usage == expected_usage
    assert not report.findings
    assert report.issue is not None
    assert (report.issue.stage, report.issue.code) == (stage, code)
    dependency_order = [
        stages.capture,
        stages.build_prompt,
        stages.generate,
        stages.parse,
    ]
    for not_started in dependency_order[dependency_order.index(failing) + 1 :]:
        not_started.assert_not_called()
    failing.assert_called_once()


def test_cancelled_before_capture_starts_no_work(stages: Mock) -> None:
    # 在采集前设置取消信号，确保后续阶段没有开始执行。
    report = review(stages, is_cancelled=lambda: True)

    assert report.status == ReviewStatus.CANCELLED
    assert report.snapshot is None
    assert report.issue is not None
    assert (report.issue.stage, report.issue.code) == ("capture", "cancelled")
    assert stages.mock_calls == []


@pytest.mark.parametrize("cancel", [True, False])
def test_stops_before_parse_and_keeps_model_usage(
    stages: Mock, monkeypatch: pytest.MonkeyPatch, cancel: bool
) -> None:
    # 在收到模型响应后取消或耗尽期限，核对已收到的用量仍写入报告。
    clock = SimpleNamespace(now=0.0, cancelled=False)
    monkeypatch.setattr("reviewguard.review.single.monotonic", lambda: clock.now)

    def generate(prompt: str, remaining: float) -> ReviewModelResult:
        if cancel:
            clock.cancelled = True
        else:
            clock.now += remaining
        return ReviewModelResult("late response", USAGE)

    stages.generate.side_effect = generate
    report = review(stages, timeout_seconds=5, is_cancelled=lambda: clock.cancelled)

    assert report.status == (ReviewStatus.CANCELLED if cancel else ReviewStatus.FAILED)
    assert report.issue is not None
    assert report.issue.stage == "model"
    assert report.issue.code == ("cancelled" if cancel else "deadline_exceeded")
    assert report.usage == USAGE
    stages.parse.assert_not_called()


def test_expired_capture_does_not_start_prompt(
    stages: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 在采集阶段耗尽期限，确认流程不会继续构建提示。
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr("reviewguard.review.single.monotonic", lambda: clock.now)

    def capture(request: ReviewRequest, remaining: float) -> CapturedDiff[bytes]:
        clock.now += remaining
        return CapturedDiff(SNAPSHOT, b"synthetic diff")

    stages.capture.side_effect = capture
    report = review(stages, timeout_seconds=5)

    assert report.status == ReviewStatus.FAILED
    assert report.issue is not None
    assert (report.issue.stage, report.issue.code) == ("capture", "deadline_exceeded")
    stages.build_prompt.assert_not_called()
    stages.generate.assert_not_called()


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan")])
def test_rejects_invalid_run_budget(stages: Mock, timeout: float) -> None:
    # 用非法总时限启动审查，确认配置校验先于实际工作。
    with pytest.raises(ValueError, match="超时"):
        review(stages, timeout_seconds=timeout)

    assert stages.mock_calls == []
