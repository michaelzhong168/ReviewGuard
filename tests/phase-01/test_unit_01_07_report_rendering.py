"""使用版本化样例验证报告的可解析性和展示行为。"""

import json
from pathlib import Path

import pytest

from reviewguard.reporting.render import render_json, render_markdown
from reviewguard.schemas.review import ReviewReport


@pytest.fixture
def report_payload() -> dict:
    fixture = Path(__file__).parent / "fixtures" / "review-report-v1.json"
    return json.loads(fixture.read_bytes())


def test_json_preserves_the_versioned_report(report_payload: dict) -> None:
    # 用版本化样例执行 JSON 渲染，再解析回报告以核对契约字段。
    report = ReviewReport.model_validate_json(json.dumps(report_payload))
    output = render_json(report)

    assert json.loads(output) == report_payload
    assert ReviewReport.model_validate_json(output) == report
    assert output.endswith("\n")


def test_markdown_shows_snapshot_findings_and_issue(report_payload: dict) -> None:
    # 检查 Markdown 是否呈现快照、发现的位置与状态，以及运行中断的原因。
    report = ReviewReport.model_validate_json(json.dumps(report_payload))
    output = render_markdown(report)

    assert "审查部分完成 (`partial`)" in output
    assert "**报告版本** `1.0`" in output
    assert report_payload["snapshot"]["base_commit"] in output
    assert "index example-index-01" in output
    assert "### [P2] 空列表沿用上一次的计数" in output
    assert "src/status.py:14–16 (head)" in output
    assert "复核状态** `unverified`" in output
    assert "deadline\\_exceeded" in output


@pytest.mark.parametrize(
    ("status", "label"),
    [
        ("completed", "审查完成"),
        ("empty_diff", "差异为空"),
        ("failed", "审查失败"),
        ("cancelled", "审查已取消"),
    ],
)
def test_markdown_distinguishes_review_outcomes(
    report_payload: dict, status: str, label: str
) -> None:
    # 比较各终态的中文标签，并核对发现、原因和快照按对应状态显示。
    interrupted = status in {"failed", "cancelled"}
    report_payload.update(
        status=status,
        findings=[],
        issue=report_payload["issue"] if interrupted else None,
        snapshot=None if interrupted else report_payload["snapshot"],
    )
    report = ReviewReport.model_validate_json(json.dumps(report_payload))
    output = render_markdown(report)

    assert f"{label} (`{status}`)" in output
    assert ("## 发现（0）" in output) == (status == "completed")
    assert ("**原因**" in output) == interrupted
    assert ("**基准提交**" in output) != interrupted


def test_markdown_renders_model_and_git_text_without_markup(
    report_payload: dict,
) -> None:
    # 在模型文本和 Git 路径中加入 HTML、Markdown 与控制字符，核对它们按文本显示。
    report_payload["request"]["source"] = {
        "kind": "commits",
        "base": "refs/tags/v1",
        "head": "HEAD",
    }
    report_payload["snapshot"]["head"] = {"kind": "commit", "commit_id": "a" * 40}
    finding = report_payload["findings"][0]
    finding["title"] = "[跳转](https://example.com)"
    finding["description"] = "第一行\n# 第二行\x1b[2J <img src=x>"
    finding["location"].update(path="src/a[b].py", side="base", end_line=14)
    report = ReviewReport.model_validate_json(json.dumps(report_payload))
    output = render_markdown(report)

    assert "commits (refs/tags/v1..HEAD)" in output
    assert "commit " + "a" * 40 in output
    assert r"\[跳转\](https://example.com)" in output
    assert r"src/a\[b\].py:14 (base)" in output
    assert r"第一行\\n\# 第二行\\x1b\[2J &lt;img src=x&gt;" in output
    assert "\x1b" not in output
