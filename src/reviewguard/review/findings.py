"""在固定 Diff 中定位、去重并排序候选发现。"""

from bisect import bisect_right
from collections.abc import Iterable
from dataclasses import dataclass

from reviewguard.schemas.review import (
    DiffSide,
    Finding,
    FindingLocation,
    ReviewSnapshot,
    Severity,
    VerificationStatus,
)


@dataclass(frozen=True, slots=True)
class LocatedFinding:
    """代表发现及其在原候选列表中的零基索引。"""

    finding: Finding
    source_indices: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class NormalizedFindings:
    """固定快照中的定位结果和按输入顺序保留的原候选。"""

    snapshot: ReviewSnapshot
    candidates: tuple[Finding, ...]
    located: tuple[LocatedFinding, ...]
    unlocated_indices: tuple[int, ...]


def normalize_findings(
    candidates: Iterable[Finding],
    *,
    snapshot: ReviewSnapshot,
    diff_locations: Iterable[FindingLocation],
    changed_locations: Iterable[FindingLocation] | None = None,
) -> NormalizedFindings:
    """根据同一固定快照的 Diff 行区间核对已校验的候选。

    定位要求路径、侧别和闭区间内的每一行均有映射。相邻区间可连续覆盖。
    提供 changed_locations 时，区间还须与至少一个变更行重叠。
    同一位置和验证状态下，折叠空白后的标题和描述均一致时合并候选，
    优先保留最高严重度的原发现。调用方通过索引访问原候选及未定位项。
    """
    snapshot = snapshot.model_copy(deep=True)
    coverage = _index_diff_locations(diff_locations)
    changed = (
        _index_diff_locations(changed_locations)
        if changed_locations is not None
        else None
    )
    originals = tuple(candidate.model_copy(deep=True) for candidate in candidates)
    groups: dict[
        tuple[str, DiffSide, int, int, str, str, str, str, VerificationStatus],
        list[int],
    ] = {}
    unlocated_indices: list[int] = []

    for index, candidate in enumerate(originals):
        location = candidate.location
        ranges = coverage.get((location.path, location.side), [])
        range_index = (
            bisect_right(ranges, location.start_line, key=lambda lines: lines[0]) - 1
        )
        if range_index < 0 or location.end_line > ranges[range_index][1]:
            unlocated_indices.append(index)
            continue
        if changed is not None:
            changes = changed.get((location.path, location.side), [])
            change_index = (
                bisect_right(changes, location.end_line, key=lambda lines: lines[0]) - 1
            )
            if change_index < 0 or changes[change_index][1] < location.start_line:
                unlocated_indices.append(index)
                continue
        groups.setdefault(_finding_key(candidate), []).append(index)

    located = []
    for indices in groups.values():
        representative = min(
            (originals[index] for index in indices), key=_representative_key
        )
        located.append(
            LocatedFinding(representative.model_copy(deep=True), tuple(indices))
        )
    located.sort(key=lambda item: (item.finding.severity, _finding_key(item.finding)))

    return NormalizedFindings(
        snapshot=snapshot,
        candidates=originals,
        located=tuple(located),
        unlocated_indices=tuple(unlocated_indices),
    )


def _index_diff_locations(
    diff_locations: Iterable[FindingLocation],
) -> dict[tuple[str, DiffSide], list[tuple[int, int]]]:
    ranges_by_side: dict[tuple[str, DiffSide], list[tuple[int, int]]] = {}
    for location in diff_locations:
        ranges_by_side.setdefault((location.path, location.side), []).append(
            (location.start_line, location.end_line)
        )

    for ranges in ranges_by_side.values():
        merged: list[tuple[int, int]] = []
        for start, end in sorted(ranges):
            if merged and start <= merged[-1][1] + 1:
                previous_start, previous_end = merged[-1]
                merged[-1] = (previous_start, max(previous_end, end))
            else:
                merged.append((start, end))
        ranges[:] = merged
    return ranges_by_side


def _finding_key(
    finding: Finding,
) -> tuple[str, DiffSide, int, int, str, str, str, str, VerificationStatus]:
    location = finding.location
    return (
        location.path,
        location.side,
        location.start_line,
        location.end_line,
        " ".join(finding.title.split()),
        " ".join(finding.description.split()),
        " ".join((finding.trigger or "").split()),
        " ".join((finding.impact or "").split()),
        finding.verification,
    )


def _representative_key(finding: Finding) -> tuple[Severity, str, str]:
    return finding.severity, finding.title, finding.description
