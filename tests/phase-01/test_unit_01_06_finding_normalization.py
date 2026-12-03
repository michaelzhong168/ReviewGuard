"""通过归一化入口验证 Diff 定位、去重和快照关联。"""

from reviewguard.review.findings import normalize_findings
from reviewguard.schemas.review import (
    CommitSnapshot,
    DiffSide,
    Finding,
    FindingLocation,
    IndexSnapshot,
    ReviewSnapshot,
    Severity,
    VerificationStatus,
)


def _snapshot() -> ReviewSnapshot:
    return ReviewSnapshot(
        base_commit="a" * 40,
        head=CommitSnapshot(kind="commit", commit_id="b" * 40),
    )


def _location(
    path: str, side: DiffSide, start_line: int, end_line: int
) -> FindingLocation:
    return FindingLocation(
        path=path, side=side, start_line=start_line, end_line=end_line
    )


def _finding(
    location: FindingLocation,
    *,
    severity: Severity = Severity.P2,
    title: str = "缺少校验",
    description: str = "无法处理空值",
    verification: VerificationStatus = VerificationStatus.UNVERIFIED,
) -> Finding:
    return Finding(
        location=location,
        severity=severity,
        title=title,
        description=description,
        verification=verification,
    )


def test_requires_full_coverage_on_the_exact_path_and_side() -> None:
    # 准备位于不同文件和侧别的候选，核对候选范围必须完整落在目标差异中。
    diff_locations = [
        _location("renamed.py", DiffSide.HEAD, 12, 14),
        _location("renamed.py", DiffSide.HEAD, 5, 7),
        _location("renamed.py", DiffSide.HEAD, 8, 9),
        _location("renamed.py", DiffSide.HEAD, 6, 6),
        _location("original.py", DiffSide.BASE, 3, 5),
    ]
    candidates = [
        _finding(_location("renamed.py", DiffSide.HEAD, 5, 9)),
        _finding(_location("renamed.py", DiffSide.HEAD, 9, 12)),
        _finding(_location("renamed.py", DiffSide.HEAD, 10, 10)),
        _finding(_location("renamed.py", DiffSide.HEAD, 4, 5)),
        _finding(_location("renamed.py", DiffSide.HEAD, 12, 15)),
        _finding(_location("original.py", DiffSide.HEAD, 5, 5)),
        _finding(_location("renamed.py", DiffSide.BASE, 5, 5)),
        _finding(_location("original.py", DiffSide.BASE, 5, 5)),
    ]

    result = normalize_findings(
        iter(candidates), snapshot=_snapshot(), diff_locations=iter(diff_locations)
    )

    assert [entry.finding for entry in result.located] == [candidates[7], candidates[0]]
    assert result.unlocated_indices == (1, 2, 3, 4, 5, 6)
    assert result.candidates == tuple(candidates)


def test_keeps_findings_distinct_by_file_side_range_text_and_verification() -> None:
    # 改动发现的路径、侧别、范围、文本或验证状态，确认这些差异会参与去重判断。
    base = _location("a.py", DiffSide.BASE, 10, 10)
    head = _location("a.py", DiffSide.HEAD, 10, 10)
    other_line = _location("a.py", DiffSide.HEAD, 11, 11)
    other_file = _location("b.py", DiffSide.HEAD, 10, 10)
    candidates = [
        _finding(base),
        _finding(head),
        _finding(head, title="缺少默认值"),
        _finding(head, description="无法处理空列表"),
        _finding(head, verification=VerificationStatus.CONFIRMED),
        _finding(other_line),
        _finding(other_file),
    ]

    result = normalize_findings(
        candidates,
        snapshot=_snapshot(),
        diff_locations=[other_file, other_line, head, base],
    )

    assert {entry.source_indices for entry in result.located} == {
        (index,) for index in range(len(candidates))
    }
    assert result.unlocated_indices == ()


def test_deduplicates_with_stable_representatives_and_original_indices() -> None:
    # 加入重复候选，核对代表项、结果顺序以及原始候选索引都可追溯。
    location = _location("z.py", DiffSide.HEAD, 8, 8)
    other_file = _location("a.py", DiffSide.HEAD, 4, 4)
    lowest = _finding(location, title="missing check", severity=Severity.P3)
    highest = _finding(location, title="missing check", severity=Severity.P1)
    highest_with_spacing = _finding(
        location, title="missing\tcheck", severity=Severity.P1
    )
    independent = _finding(other_file)

    for candidates in [
        (lowest, highest, independent, highest_with_spacing),
        (highest_with_spacing, independent, highest, lowest),
    ]:
        result = normalize_findings(
            candidates, snapshot=_snapshot(), diff_locations=[other_file, location]
        )

        assert [entry.finding for entry in result.located] == [
            highest_with_spacing,
            independent,
        ]
        assert result.candidates == candidates
        assert result.located[0].source_indices == tuple(
            index for index, finding in enumerate(candidates) if finding != independent
        )
        assert result.located[1].source_indices == (candidates.index(independent),)
        assert result.unlocated_indices == ()


def test_preserves_snapshot_and_original_candidate_when_review_continues() -> None:
    # 混合有效和无效候选，核对有效发现可继续处理，诊断保留快照和原始候选。
    staged = ReviewSnapshot(
        base_commit="a" * 40,
        head=IndexSnapshot(kind="index", snapshot_id="captured-index"),
    )
    location = _location("a.py", DiffSide.HEAD, 1, 1)
    candidate = _finding(location)
    result = normalize_findings([candidate], snapshot=staged, diff_locations=[location])

    assert result.snapshot == staged
    assert result.candidates == (candidate,)
    staged.head.snapshot_id = "new-index"
    candidate.location.start_line = 2
    result.located[0].finding.verification = VerificationStatus.CONFIRMED

    assert result.snapshot.head == IndexSnapshot(
        kind="index", snapshot_id="captured-index"
    )
    assert result.candidates[0].location.start_line == 1
    assert result.candidates[0].verification == VerificationStatus.UNVERIFIED


def test_empty_diff_cannot_locate_findings() -> None:
    # 在空差异中传入候选，确认没有可用于定位的变更行。
    snapshot = _snapshot()
    candidate = _finding(_location("a.py", DiffSide.HEAD, 1, 1))

    result = normalize_findings([candidate], snapshot=snapshot, diff_locations=[])

    assert result.snapshot == snapshot
    assert result.located == ()
    assert result.unlocated_indices == (0,)


def test_no_candidates_returns_empty_result() -> None:
    # 不提供任何候选，确认没有发现或定位错误。
    location = _location("a.py", DiffSide.HEAD, 1, 1)

    result = normalize_findings([], snapshot=_snapshot(), diff_locations=[location])

    assert result.candidates == result.located == result.unlocated_indices == ()


def test_context_range_must_intersect_a_change_on_the_same_side() -> None:
    # 让候选范围分别覆盖上下文和实际变更，核对同侧变更必须与该范围相交。
    coverage = [
        _location("a.py", DiffSide.BASE, 1, 10),
        _location("a.py", DiffSide.HEAD, 1, 10),
    ]
    candidates = [
        _finding(_location("a.py", DiffSide.HEAD, 1, 2)),
        _finding(_location("a.py", DiffSide.HEAD, 3, 5)),
        _finding(_location("a.py", DiffSide.BASE, 3, 5)),
        _finding(_location("a.py", DiffSide.HEAD, 6, 7)),
    ]

    result = normalize_findings(
        candidates,
        snapshot=_snapshot(),
        diff_locations=coverage,
        changed_locations=[_location("a.py", DiffSide.HEAD, 5, 5)],
    )

    assert [entry.finding for entry in result.located] == [candidates[1]]
    assert result.unlocated_indices == (0, 2, 3)
