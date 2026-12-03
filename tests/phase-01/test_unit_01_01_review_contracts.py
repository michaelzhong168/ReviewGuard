"""通过公开模型验证审查契约及合成 JSON 样例。"""

import json
from pathlib import Path

import pytest
from pydantic import BaseModel, ValidationError

from reviewguard.schemas.review import ReviewReport, ReviewRequest

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def report_payload() -> dict:
    return json.loads((FIXTURES / "review-report-v1.json").read_bytes())


@pytest.mark.parametrize(
    ("model", "filename"),
    [(ReviewRequest, "review-request.json"), (ReviewReport, "review-report-v1.json")],
)
def test_json_examples_round_trip(model: type[BaseModel], filename: str) -> None:
    # 用公开模型读取版本化 JSON 样例，核对往返序列化可以还原原始数据。
    original = (FIXTURES / filename).read_bytes()
    instance = model.model_validate_json(original)
    serialized = instance.model_dump_json()

    assert json.loads(serialized) == json.loads(original)
    assert model.model_validate_json(serialized) == instance
    assert model.model_validate(instance.model_dump()) == instance


def test_completed_commit_review_without_findings(report_payload: dict) -> None:
    # 构造已完成的提交审查，验证发现为空也能生成合法报告。
    report_payload.update(
        request=json.loads((FIXTURES / "review-request.json").read_bytes()),
        status="completed",
        findings=[],
        issue=None,
    )
    report_payload["snapshot"]["base_commit"] = "b" * 64
    report_payload["snapshot"]["head"] = {"kind": "commit", "commit_id": "a" * 64}

    report = ReviewReport.model_validate_json(json.dumps(report_payload))

    assert json.loads(report.model_dump_json()) == report_payload


def test_completed_report_can_include_verified_base_side_finding(
    report_payload: dict,
) -> None:
    # 用 base 侧的已验证发现覆盖删除行等位于旧版本的报告位置。
    report_payload.update(status="completed", issue=None)
    finding = report_payload["findings"][0]
    finding["verification"] = "confirmed"
    finding["location"]["side"] = "base"
    finding["location"]["path"] = "src/旧 状态.py"

    report = ReviewReport.model_validate_json(json.dumps(report_payload))

    assert json.loads(report.model_dump_json()) == report_payload


def test_snapshot_rejects_unresolved_commit(report_payload: dict) -> None:
    # 将快照中的完整提交 ID 换成未解析引用，确认校验会拒绝。
    report_payload["snapshot"]["base_commit"] = "HEAD"

    with pytest.raises(ValidationError) as raised:
        ReviewReport.model_validate_json(json.dumps(report_payload))

    assert raised.value.errors()[0]["loc"] == ("snapshot", "base_commit")


@pytest.mark.parametrize(
    ("status", "has_snapshot", "has_issue", "keep_findings"),
    [
        ("empty_diff", True, False, False),
        ("partial", True, True, True),
        ("partial", True, True, False),
        ("failed", False, True, False),
        ("failed", True, True, False),
        ("cancelled", False, True, False),
        ("cancelled", True, True, True),
    ],
)
def test_distinct_report_outcomes(
    report_payload: dict,
    status: str,
    has_snapshot: bool,
    has_issue: bool,
    keep_findings: bool,
) -> None:
    # 构造不同运行结果，核对各自允许的快照、发现和问题字段。
    report_payload.update(
        status=status,
        snapshot=report_payload["snapshot"] if has_snapshot else None,
        findings=report_payload["findings"] if keep_findings else [],
        issue=report_payload["issue"] if has_issue else None,
    )

    report = ReviewReport.model_validate_json(json.dumps(report_payload))

    assert json.loads(report.model_dump_json()) == report_payload


def test_finding_defaults_to_unverified(report_payload: dict) -> None:
    # 省略发现的验证状态，核对默认状态为未验证。
    del report_payload["findings"][0]["verification"]

    report = ReviewReport.model_validate_json(json.dumps(report_payload))

    assert report.findings[0].verification.value == "unverified"


@pytest.mark.parametrize(
    ("patch", "location"),
    [
        ({"severity": "P4"}, ("severity",)),
        ({"verification": "complete"}, ("verification",)),
    ],
)
def test_finding_rejects_invalid_enums(
    report_payload: dict, patch: dict, location: tuple[str, ...]
) -> None:
    # 覆盖非法枚举值，避免报告接受未定义的严重度、侧别或验证状态。
    report_payload["findings"][0].update(patch)

    with pytest.raises(ValidationError) as raised:
        ReviewReport.model_validate_json(json.dumps(report_payload))

    assert raised.value.errors()[0]["loc"] == ("findings", 0, *location)


@pytest.mark.parametrize(
    ("field", "value", "error_location"),
    [
        ("path", None, ("path",)),
        ("path", " ", ("path",)),
        ("path", "/src/status.py", ("path",)),
        ("path", "src/../status.py", ("path",)),
        ("path", "src/status\0.py", ("path",)),
        ("side", "both", ("side",)),
        ("start_line", 0, ("start_line",)),
        ("start_line", True, ("start_line",)),
        ("end_line", 13, ()),
    ],
)
def test_finding_requires_valid_location(
    report_payload: dict, field: str, value: object, error_location: tuple[str, ...]
) -> None:
    # 分别传入非法路径和行号范围，确认结构化位置确实受约束。
    location = report_payload["findings"][0]["location"]
    if value is None:
        del location[field]
    else:
        location[field] = value

    with pytest.raises(ValidationError) as raised:
        ReviewReport.model_validate_json(json.dumps(report_payload))

    assert raised.value.errors()[0]["loc"] == (
        "findings",
        0,
        "location",
        *error_location,
    )


@pytest.mark.parametrize(
    ("patch", "location"),
    [
        ({"schema_version": "2.0"}, ("schema_version",)),
        ({"status": "done"}, ("status",)),
        ({"status": "completed", "issue": None, "snapshot": None}, ()),
        ({"status": "empty_diff", "issue": None}, ()),
        ({"status": "failed"}, ()),
        ({"issue": None}, ()),
        ({"status": "completed"}, ()),
        (
            {
                "request": {
                    "repository_id": "example",
                    "source": {"kind": "commits", "base": "a", "head": "b"},
                }
            },
            (),
        ),
    ],
)
def test_report_rejects_inconsistent_outcomes(
    report_payload: dict, patch: dict, location: tuple[str, ...]
) -> None:
    # 组合互相冲突的报告字段，核对每种矛盾都会被校验拒绝。
    report_payload.update(patch)

    with pytest.raises(ValidationError) as raised:
        ReviewReport.model_validate_json(json.dumps(report_payload))

    assert raised.value.errors()[0]["loc"] == location


def test_report_requires_explicit_schema_version(report_payload: dict) -> None:
    # 删掉版本字段，确认读取报告时必须获得显式的契约版本。
    del report_payload["schema_version"]

    with pytest.raises(ValidationError, match="schema_version"):
        ReviewReport.model_validate_json(json.dumps(report_payload))


@pytest.mark.parametrize(
    "source",
    [{"kind": "staged", "base": "main"}, {"kind": "commits", "base": "main"}],
)
def test_request_rejects_inconsistent_sources(source: dict) -> None:
    # 构造参数互相冲突的审查来源，核对请求在进入 Git 前即可被拒绝。
    with pytest.raises(ValidationError, match="source"):
        ReviewRequest.model_validate({"repository_id": "example", "source": source})
