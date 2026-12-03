"""将带定位的 Diff 行转换为有界的审查消息。"""

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Literal

from reviewguard.prompts.review import REVIEW_PROMPT_VERSION, REVIEW_SYSTEM_MESSAGE

_DATA_PREFIX = '{"diff_lines":['
_DATA_SUFFIX = "]}"
_BASE_INPUT_BYTES = len((REVIEW_SYSTEM_MESSAGE + _DATA_PREFIX + _DATA_SUFFIX).encode())


@dataclass(frozen=True)
class LinePosition:
    """单侧的位置。path 为原始仓库相对路径，line 从 1 开始。"""

    path: str = field(repr=False)
    line: int

    def __post_init__(self) -> None:
        if self.line < 1:
            raise ValueError("Diff 行号必须从 1 开始")


@dataclass(frozen=True)
class DiffLineLocation:
    """新增行只有 head，删除行只有 base，上下文行携带两侧位置。"""

    base: LinePosition | None = None
    head: LinePosition | None = None

    def __post_init__(self) -> None:
        if self.base is None and self.head is None:
            raise ValueError("Diff 行必须提供至少一侧位置")

    @property
    def is_context(self) -> bool:
        """两侧均有坐标时，该行是上下文。"""
        return self.base is not None and self.head is not None


@dataclass(frozen=True)
class DiffLine:
    """调用方从固定 Diff 提供的一行原始代码及其定位。"""

    location: DiffLineLocation
    text: str = field(repr=False)
    has_newline: bool = True


class PromptBudgetError(ValueError):
    """预算不足以容纳固定策略及空 Diff 数据。"""


@dataclass(frozen=True)
class ReviewPrompt:
    """两条消息正文与预算覆盖记录，坐标列表沿用原 Diff 顺序。"""

    template_version: str
    system_message: str = field(repr=False)
    user_message: str = field(repr=False)
    input_bytes: int
    included_locations: tuple[DiffLineLocation, ...]
    omitted_locations: tuple[DiffLineLocation, ...]
    included_lines: tuple[DiffLine, ...] = field(default=(), repr=False, compare=False)

    @property
    def omission_reason(self) -> Literal["input_budget"] | None:
        """预算裁剪的稳定原因码。"""
        return "input_budget" if self.omitted_locations else None

    @property
    def estimated_input_tokens(self) -> int:
        """每四个正文 UTF-8 字节粗估一个 Token，向上取整。"""
        return (self.input_bytes + 3) // 4


def build_review_prompt(
    lines: Sequence[DiffLine], *, max_input_bytes: int
) -> ReviewPrompt:
    """在两条消息正文的字节上限内优先装入变更行。

    同优先级按源顺序尝试，超限行整体跳过。输出仍沿用原顺序。
    固定策略与空数据超过上限时抛出 PromptBudgetError。此函数无 I/O。
    """
    if max_input_bytes < _BASE_INPUT_BYTES:
        raise PromptBudgetError(
            f"输入预算至少需要 {_BASE_INPUT_BYTES} 字节以容纳固定审查提示"
        )

    input_bytes = _BASE_INPUT_BYTES
    included: dict[int, str] = {}
    for index, line in sorted(
        enumerate(lines), key=lambda item: item[1].location.is_context
    ):
        remaining = max_input_bytes - input_bytes
        if len(line.text) > remaining:
            continue

        payload = json.dumps(asdict(line), ensure_ascii=True, separators=(",", ":"))
        cost = len(payload) + bool(included)  # ASCII 数据行及其分隔逗号。
        if cost <= remaining:
            included[index] = payload
            input_bytes += cost

    payloads = []
    included_locations = []
    omitted_locations = []
    for index, line in enumerate(lines):
        if index in included:
            payloads.append(included[index])
            included_locations.append(line.location)
        else:
            omitted_locations.append(line.location)

    return ReviewPrompt(
        template_version=REVIEW_PROMPT_VERSION,
        system_message=REVIEW_SYSTEM_MESSAGE,
        user_message=_DATA_PREFIX + ",".join(payloads) + _DATA_SUFFIX,
        input_bytes=input_bytes,
        included_locations=tuple(included_locations),
        omitted_locations=tuple(omitted_locations),
        included_lines=tuple(lines[index] for index in sorted(included)),
    )
