"""将已证实且可锚定的候选转为 GitHub 行评论预览。"""

from dataclasses import dataclass

from reviewguard.schemas.review import CommitSnapshot, DiffSide, ReviewReport, Verdict


@dataclass(frozen=True)
class ReviewCommentPreview:
    """固定 head 下的一条评论数据及报告中的原候选 ID。"""

    candidate_id: str
    commit_id: str
    path: str
    side: str
    line: int
    body: str


def build_comment_preview(
    report: ReviewReport, *, enabled: bool = False
) -> tuple[ReviewCommentPreview, ...]:
    """预览显式启用后，仅使用固定提交范围内有核对证据的确认候选。"""
    if (
        not enabled
        or report.verification is None
        or report.snapshot is None
        or not isinstance(report.snapshot.head, CommitSnapshot)
    ):
        return ()

    previews = []
    for result in report.verification.results:
        if result.verdict != Verdict.CONFIRMED:
            continue
        candidate = result.candidate
        finding = candidate.finding
        location = finding.location
        if not any(
            evidence.location == location
            and evidence.evidence_id in result.cited_evidence_ids
            for evidence in result.evidence
        ):
            continue
        previews.append(
            ReviewCommentPreview(
                candidate_id=candidate.candidate_id,
                commit_id=report.snapshot.head.commit_id,
                path=location.path,
                side="RIGHT" if location.side == DiffSide.HEAD else "LEFT",
                line=location.start_line,
                body=f"[{finding.severity}] {finding.title}\n\n{finding.description}",
            )
        )
    return tuple(previews)
