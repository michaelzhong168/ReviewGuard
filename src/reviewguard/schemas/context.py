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


class ExtensionSource(_ContextModel):
    """外部指导或资料的引用和实际纳入量。"""

    kind: Literal["skill", "rag"]
    name: str
    source: str
    version: str
    digest: str
    start_line: PositiveInt
    end_line: PositiveInt
    prompt_bytes: NonNegativeInt = 0
    truncated: bool = False


class ExternalTool(_ContextModel):
    """本次运行可用的外部工具及其批准版本。"""

    name: str
    source: str
    version: str


class ExternalCall(_ContextModel):
    """工具调用结果的元数据。"""

    name: str
    call_id: str
    status: str
    output_bytes: NonNegativeInt
    truncated: bool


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
    external_sources: tuple[ExtensionSource, ...] = ()
    external_tools: tuple[ExternalTool, ...] = ()
    external_calls: tuple[ExternalCall, ...] = ()
