"""按固定版本收集、排序和裁剪高级审查上下文。"""

import ast
import json
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import PurePosixPath

from reviewguard.context.catalog import CatalogEntry, Side, read_entry
from reviewguard.context.review import ReviewPrompt
from reviewguard.schemas.context import ContextFile, ContextManifest, ContextSource
from reviewguard.tools.git import GitRepository
from reviewguard.tools.git_diff import DiffSkipReason, GitDiff, GitFileVersion
from reviewguard.tools.semgrep import scan_python
from reviewguard.tools.symbols import python_symbols

_MAX_CHANGED_FILES = 64
_MAX_RELATED_FILES = 12
_MAX_STATIC_FILES = 16
_MAX_FRAGMENTS = 128
_WINDOW = 6
type FileKey = tuple[Side, GitFileVersion]
type RelatedReason = tuple[set[str], str]


@dataclass(frozen=True)
class Fragment:
    """保留片段优先级及合并前的选取理由。"""

    first: int
    last: int
    priority: int
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class AdvancedInput:
    """完成策略筛选的 Diff、片段和报告元数据。"""

    diff: GitDiff
    contents: dict[FileKey, list[str]]
    fragments: tuple[tuple[FileKey, Fragment], ...]
    manifest: ContextManifest

    def add_to_prompt(
        self, prompt: ReviewPrompt, limit: int
    ) -> tuple[ReviewPrompt, ContextManifest]:
        """使用实际 UTF-8 JSON 字节裁剪补充片段。"""
        records = []
        selected = []
        omitted = []
        diff_positions = {
            (side, position.path, position.line)
            for location in prompt.included_locations
            for side, position in (("base", location.base), ("head", location.head))
            if position is not None
        }
        used = prompt.input_bytes
        prefix = ',"supplemental_context":['
        for (side, file), fragment in self.fragments:
            lines = {
                line: self.contents[side, file][line - 1]
                for line in range(fragment.first, fragment.last + 1)
                if (side, file.path, line) not in diff_positions
            }
            if not lines:
                continue
            for first, last in _chunks(_ranges(list(lines))):
                source = _source(
                    side,
                    file,
                    Fragment(first, last, fragment.priority, fragment.reasons),
                )
                record = json.dumps(
                    {
                        "source": source.model_dump(mode="json"),
                        "lines": [lines[line] for line in range(first, last + 1)],
                    },
                    ensure_ascii=True,
                    separators=(",", ":"),
                )
                cost = len(record) + (1 if records else len(prefix) + 1)
                if used + cost > limit:
                    omitted.append(source)
                    continue
                records.append(record)
                selected.append(source)
                used += cost
        static_prefix = ',"static_matches":'
        static_payload = json.dumps(
            [hit.model_dump(mode="json") for hit in self.manifest.static_matches],
            ensure_ascii=True,
            separators=(",", ":"),
        )
        diagnostics = self.manifest.diagnostics
        suffix = prefix + ",".join(records) + "]" if records else ""
        if self.manifest.static_matches:
            if used + len(static_prefix) + len(static_payload) <= limit:
                suffix += static_prefix + static_payload
                used += len(static_prefix) + len(static_payload)
            else:
                diagnostics += ("static_matches_input_budget",)
        if omitted:
            diagnostics += ("supplemental_input_budget",)
        updated = replace(
            prompt,
            user_message=prompt.user_message[:-1] + suffix + "}",
            input_bytes=used,
        )
        return updated, self.manifest.model_copy(
            update={
                "selected": tuple(selected),
                "omitted": self.manifest.omitted + tuple(omitted),
                "diagnostics": diagnostics,
                "reviewer_input_bytes": used,
                "estimated_reviewer_tokens": updated.estimated_input_tokens,
            }
        )


def allocate_context(limit: int, signals: tuple[str, ...]) -> tuple[int, int]:
    """分配 Reviewer 与 Verifier 的单次正文上限。"""
    verifier = limit * (40 if signals else 30) // 100
    return limit - verifier, verifier


def collect_advanced(
    repository: GitRepository, diff: GitDiff, limit: int, *, scanner_seconds: float
) -> AdvancedInput:
    """在同一固定快照读取两侧变更和直接相关的 Python 文件。"""
    decisions = []
    contents = {}
    fragments = defaultdict(list)
    positions = defaultdict(list)
    diagnostics = set()
    filtered = []
    python_targets = []
    excluded_head = {
        file.head.path
        for file in diff.files
        if file.head is not None and file.skip_reason
    }

    def include(side: Side, file: GitFileVersion, entry: CatalogEntry) -> None:
        shown_path = file.path.encode(errors="backslashreplace").decode()
        decisions.append(
            ContextFile(
                side=side,
                path=shown_path,
                object_id=file.object_id,
                decision=entry.decision,
            )
        )
        if entry.data is not None:
            contents[side, file] = _git_lines(entry.data)

    for index, change in enumerate(diff.files):
        accepted = change.skip_reason is None
        for side, file in (("base", change.base), ("head", change.head)):
            if file is None:
                continue
            if change.skip_reason:
                entry = CatalogEntry(change.skip_reason.value)
            elif index >= _MAX_CHANGED_FILES:
                entry = CatalogEntry("changed_file_limit")
            else:
                entry = read_entry(repository, diff, side, file)
            include(side, file, entry)
            accepted &= entry.data is not None
        filtered.append(
            change
            if accepted
            else replace(
                change,
                hunks=(),
                skip_reason=change.skip_reason or DiffSkipReason.CONTEXT_POLICY,
            )
        )
        if not accepted:
            contents.pop(("base", change.base), None)
            contents.pop(("head", change.head), None)
            continue
        for side, file in (("base", change.base), ("head", change.head)):
            if file is None:
                continue
            key = (side, file)
            lines = contents[key]
            changed = [
                line.base_line if side == "base" else line.head_line
                for hunk in change.hunks
                for line in hunk.lines
                if (
                    line.head_line is None if side == "base" else line.base_line is None
                )
            ]
            positions[key] = [line for line in changed if line is not None]
            for first, last in _ranges(positions[key]):
                fragments[key].append(
                    Fragment(
                        max(1, first - _WINDOW),
                        min(len(lines), last + _WINDOW),
                        0,
                        ("change_window",),
                    )
                )
            if not file.path.endswith(".py"):
                if changed:
                    diagnostics.add("unsupported_symbol_language")
                continue
            data = "\n".join(lines).encode()
            if side == "head" and changed:
                python_targets.append((file, data))
            symbols = python_symbols(data)
            if symbols is None:
                diagnostics.add("python_parse_failed")
                continue
            for symbol in symbols:
                if symbol.last - symbol.first < 48 and any(
                    symbol.first <= line <= symbol.last for line in positions[key]
                ):
                    fragments[key].append(
                        Fragment(
                            symbol.first, symbol.last, 1, ("enclosing_definition",)
                        )
                    )
    changed_heads = {file.head.path for file in diff.files if file.head is not None}
    related, related_limited = _related(
        repository, diff, contents, positions, excluded_head | changed_heads
    )
    if related_limited:
        diagnostics.add("related_file_limit")
    for key, reasons in related.items():
        side, file = key
        entry = read_entry(repository, diff, side, file)
        include(side, file, entry)
        if entry.data is None:
            continue
        symbols = python_symbols(entry.data)
        if symbols is None:
            diagnostics.add("python_parse_failed")
        for names, reason in reasons:
            matches = [
                symbol for symbol in symbols or () if not names or symbol.name in names
            ]
            if matches:
                fragments[key].extend(
                    Fragment(item.first, item.last, 2, (reason,))
                    for item in matches[:4]
                )
            elif contents[key]:
                fragments[key].append(
                    Fragment(1, min(12, len(contents[key])), 2, (reason,))
                )

    if len(python_targets) > _MAX_STATIC_FILES:
        diagnostics.add("semgrep_target_limit")
    matches, scanner_status = scan_python(
        python_targets[:_MAX_STATIC_FILES], scanner_seconds
    )
    diagnostics.add(scanner_status)
    signals = tuple(
        signal
        for signal, condition in (
            ("multiple_files", len(diff.files) > 1),
            ("large_diff", sum(map(len, positions.values())) >= 40),
            ("static_rule_match", bool(matches)),
        )
        if condition
    )
    reviewer, verifier = allocate_context(limit, signals)
    ranked = sorted(
        (
            (key, fragment)
            for key, spans in fragments.items()
            for fragment in _merge(spans)
        ),
        key=lambda pair: (pair[1].priority, pair[0][1].path, pair[0][0], pair[1].first),
    )
    if len(ranked) > _MAX_FRAGMENTS:
        diagnostics.add("fragment_limit")
    return AdvancedInput(
        replace(diff, files=tuple(filtered)),
        contents,
        tuple(ranked[:_MAX_FRAGMENTS]),
        ContextManifest(
            files=tuple(decisions),
            static_matches=matches,
            diagnostics=tuple(sorted(diagnostics)),
            risk_signals=signals,
            reviewer_limit=reviewer,
            verifier_limit=verifier,
            omitted=tuple(
                _source(*key, fragment) for key, fragment in ranked[_MAX_FRAGMENTS:]
            ),
        ),
    )


def _git_lines(data: bytes) -> list[str]:
    return data.removesuffix(b"\n").decode().split("\n") if data else []


def _source(side: Side, file: GitFileVersion, fragment: Fragment) -> ContextSource:
    return ContextSource(
        side=side,
        path=file.path,
        object_id=file.object_id,
        start_line=fragment.first,
        end_line=fragment.last,
        reasons=fragment.reasons,
    )


def _ranges(lines: list[int]) -> list[tuple[int, int]]:
    ranges = []
    for line in sorted(set(lines)):
        if ranges and line == ranges[-1][1] + 1:
            ranges[-1] = (ranges[-1][0], line)
        else:
            ranges.append((line, line))
    return ranges


def _chunks(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    return [
        (offset, min(last, offset + 15))
        for first, last in ranges
        for offset in range(first, last + 1, 16)
    ]


def _merge(fragments: list[Fragment]) -> list[Fragment]:
    merged: list[Fragment] = []
    for span in sorted(fragments, key=lambda item: (item.first, item.last)):
        if merged and span.first <= merged[-1].last:
            prev = merged.pop()
            span = Fragment(
                prev.first,
                max(prev.last, span.last),
                min(prev.priority, span.priority),
                tuple(sorted(set(prev.reasons + span.reasons))),
            )
        merged.append(span)
    return merged


def _related(
    repository: GitRepository,
    diff: GitDiff,
    contents: dict[FileKey, list[str]],
    positions: dict[FileKey, list[int]],
    excluded_head: set[str],
) -> tuple[dict[FileKey, list[RelatedReason]], bool]:
    changed = [
        file for side, file in positions if side == "head" and file.path.endswith(".py")
    ]
    if not changed:
        return {}, False
    limited = False
    available = {
        file.path: file
        for file in repository.snapshot_files(diff.head)
        if file.path not in excluded_head
    }
    found = defaultdict(list)
    for file in changed:
        path = PurePosixPath(file.path)
        try:
            tree = ast.parse("\n".join(contents["head", file]))
        except (SyntaxError, ValueError, RecursionError):
            continue
        roots = (
            [PurePosixPath("src"), PurePosixPath(".")]
            if path.parts[0] == "src"
            else [PurePosixPath("."), PurePosixPath("src")]
        )
        imports = []
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                module = (node.module or "").split(".") if node.module else []
                if node.level:
                    if node.level > len(path.parent.parts):
                        continue
                    parent = path.parent
                    for _ in range(node.level - 1):
                        parent = parent.parent
                    imports.append(
                        (parent.joinpath(*module), {name.name for name in node.names})
                    )
                    if node.module is None:
                        imports.extend(
                            (parent / name.name, set()) for name in node.names
                        )
                else:
                    imports.extend(
                        (root.joinpath(*module), {name.name for name in node.names})
                        for root in roots
                    )
            elif isinstance(node, ast.Import):
                imports.extend(
                    (root.joinpath(*name.name.split(".")), set())
                    for name in node.names
                    for root in roots
                )
        choices = [
            (candidate, names, "direct_import")
            for module, names in imports
            for candidate in (f"{module}.py", str(module / "__init__.py"))
        ]
        choices.extend(
            (str(candidate), set(), "related_test")
            for candidate in (
                path.with_name(f"test_{path.name}"),
                PurePosixPath("tests") / f"test_{path.name}",
                PurePosixPath("tests") / f"{path.stem}_test.py",
            )
        )
        for candidate, names, reason in choices:
            if candidate == file.path or candidate not in available:
                continue
            key = ("head", available[candidate])
            if key not in found and len(found) >= _MAX_RELATED_FILES:
                limited = True
                continue
            if (names, reason) not in found[key]:
                found[key].append((names, reason))
    return found, limited
