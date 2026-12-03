"""将版本化审查报告转换为 JSON 或 Markdown。"""

from html import escape

from reviewguard.schemas.review import (
    BranchComparison,
    CommitRange,
    ReviewReport,
    ReviewStatus,
)

_MARKDOWN_ESCAPES = str.maketrans({char: f"\\{char}" for char in "\\`*_[]#~|"})
_STATUS_LABELS = {
    ReviewStatus.COMPLETED: "审查完成",
    ReviewStatus.EMPTY_DIFF: "差异为空",
    ReviewStatus.PARTIAL: "审查部分完成",
    ReviewStatus.FAILED: "审查失败",
    ReviewStatus.CANCELLED: "审查已取消",
}


def _plain_text(value: str) -> str:
    visible = "".join(
        char if char.isprintable() else ascii(char)[1:-1] for char in value
    )
    return escape(visible, quote=False).translate(_MARKDOWN_ESCAPES)


def render_json(report: ReviewReport) -> str:
    """序列化完整报告，返回以换行结尾的单个 JSON 文档。"""
    return report.model_dump_json(indent=2, ensure_ascii=True) + "\n"


def render_markdown(report: ReviewReport) -> str:
    """生成可独立阅读的报告，将领域字段呈现为普通文本。"""
    source = report.request.source
    source_label = source.kind
    if isinstance(source, (BranchComparison, CommitRange)):
        head_ref = source.head if isinstance(source, CommitRange) else "HEAD"
        separator = ".." if isinstance(source, CommitRange) else "..."
        source_label = f"{source.kind} ({source.base}{separator}{head_ref})"

    lines = [
        "# ReviewGuard 审查报告",
        "",
        f"- **状态** {_STATUS_LABELS[report.status]} (`{report.status.value}`)",
        f"- **报告版本** `{report.schema_version}`",
        f"- **运行** {_plain_text(report.run_id)}",
        f"- **仓库** {_plain_text(report.request.repository_id)}",
        f"- **来源** {_plain_text(source_label)}",
    ]
    if report.snapshot is not None:
        if report.snapshot.base_index is not None:
            lines.append(
                f"- **基准暂存区** {_plain_text(report.snapshot.base_index.snapshot_id)}"
            )
        else:
            lines.append(f"- **基准提交** `{report.snapshot.base_commit}`")
        head = report.snapshot.head
        head_id = head.commit_id if head.kind == "commit" else head.snapshot_id
        lines.append(f"- **目标版本** {head.kind} {_plain_text(head_id)}")
    if report.coverage is not None:
        included = report.coverage.included_files
        total = report.coverage.total_files
        lines.append(
            f"- **初始 Diff 覆盖率** {included}/{total} 个变更文件（{included / total:.1%}）"
        )
    if report.exploration is not None:
        exploration = report.exploration
        lines.append(
            f"- **探索停止原因** `{exploration.stop_reason}`"
            f" · {exploration.model_steps} 轮模型 · {exploration.tool_calls} 次工具"
        )
    if report.issue is not None:
        issue = report.issue
        lines.append(
            f"- **原因** {_plain_text(issue.stage)} / {_plain_text(issue.code)}"
            f" · {_plain_text(issue.message)}"
        )
    if report.exploration is not None and report.exploration.evidence:
        lines.extend(["", "## 工具证据"])
        for evidence in report.exploration.evidence:
            location = evidence.location
            lines.append(
                f"- `{evidence.tool}` · {_plain_text(location.path)}"
                f":{location.start_line}–{location.end_line} ({location.side.value})"
            )
        lines.append("")
    if report.status == ReviewStatus.COMPLETED or report.findings:
        lines.extend(["", f"## 发现（{len(report.findings)}）"])

    for finding in report.findings:
        location = finding.location
        line_range = str(location.start_line)
        if location.end_line != location.start_line:
            line_range += f"–{location.end_line}"
        lines.extend(
            [
                "",
                f"### [{finding.severity.value}] {_plain_text(finding.title)}",
                "",
                f"- **位置** {_plain_text(location.path)}:{line_range} ({location.side.value})",
                f"- **复核状态** `{finding.verification.value}`",
                f"- **说明** {_plain_text(finding.description)}",
            ]
        )
    if report.context is not None:
        context = report.context
        lines.extend(
            [
                "",
                "## 高级上下文",
                "",
                (
                    f"- **初始审查正文** {context.reviewer_input_bytes}/{context.reviewer_limit} 字节"
                    f" · 估计 {context.estimated_reviewer_tokens} Token"
                ),
                (
                    f"- **验证正文累计** {context.verifier_input_bytes} 字节"
                    f" · 单次上限 {context.verifier_limit} 字节"
                ),
                f"- **补充片段** 纳入 {len(context.selected)} · 裁剪 {len(context.omitted)}",
            ]
        )
        for code in context.diagnostics:
            lines.append(f"- {_plain_text(code)}")
        for record in (*context.selected, *context.static_matches):
            lines.append(
                f"- {_plain_text(record.path)}:{record.start_line}–{record.end_line} ({record.side})"
                f" · {_plain_text(', '.join(record.reasons))}"
            )
        if context.external_sources or context.external_tools:
            lines.extend(["", "### 外部审查资料", ""])
        for source in context.external_sources:
            state = (
                "未纳入"
                if not source.prompt_bytes
                else "已裁剪"
                if source.truncated
                else "已纳入"
            )
            lines.append(
                f"- {_plain_text(source.kind)} {_plain_text(source.source)}"
                f" · {_plain_text(source.version)} · 第 {source.start_line}–{source.end_line} 行"
                f" · {state}，{source.prompt_bytes} 字节"
            )
        for tool in context.external_tools:
            lines.append(
                f"- {_plain_text(tool.name)} · {_plain_text(tool.source)}"
                f" · {_plain_text(tool.version)}"
            )
            for call in context.external_calls:
                if call.name == tool.name:
                    state = " · 已裁剪" if call.truncated else ""
                    lines.append(
                        f"  - {_plain_text(call.call_id)} · {_plain_text(call.status)}"
                        f" · {call.output_bytes} 字节{state}"
                    )
    if report.verification is not None:
        verification = report.verification
        lines.extend(
            [
                "",
                "## 独立验证",
                "",
                f"- **模型调用预算** {verification.model_calls}/{verification.max_candidates}",
            ]
        )
        for result in verification.results:
            candidate = result.candidate
            decision = result.verdict or result.status
            lines.extend(
                [
                    "",
                    f"### {_plain_text(candidate.candidate_id)} · {_plain_text(candidate.finding.title)}",
                    f"- **判定** `{decision.value}`",
                    f"- **理由** {_plain_text(result.reason)}",
                ]
            )
            for evidence in result.evidence:
                location = evidence.location
                lines.append(
                    f"- **证据** {_plain_text(evidence.evidence_id)} · "
                    f"{_plain_text(location.path)}:{location.start_line}–{location.end_line} "
                    f"({location.side.value}, {_plain_text(evidence.snapshot_id)})"
                )
    return "\n".join(lines) + "\n"
