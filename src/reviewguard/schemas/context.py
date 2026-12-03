"""高级上下文报告的可追溯元数据。"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, NonNegativeInt, PositiveInt


class _ContextModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class ContextFile(_ContextModel):
    """固定版本上的目录筛选决策。"""

    side: Literal["base", "head"]
    path: str
    object_id: str
    decision: str


class ContextSource(_ContextModel):
    """片段或规则命中的固定 Git 行范围。"""

    side: Literal["base", "head"]
    path: str
    object_id: str
    start_line: PositiveInt
    end_line: PositiveInt
    reasons: tuple[str, ...]


class ContextManifest(_ContextModel):
    """上下文来源、阶段额度和降级记录，不含正文。"""

    files: tuple[ContextFile, ...] = ()
    selected: tuple[ContextSource, ...] = ()
    omitted: tuple[ContextSource, ...] = ()
    static_matches: tuple[ContextSource, ...] = ()
    diagnostics: tuple[str, ...] = ()
    risk_signals: tuple[str, ...] = ()
    reviewer_limit: NonNegativeInt = 0
    verifier_limit: NonNegativeInt = 0
    reviewer_input_bytes: NonNegativeInt = 0
    verifier_input_bytes: NonNegativeInt = 0
    estimated_reviewer_tokens: NonNegativeInt = 0
