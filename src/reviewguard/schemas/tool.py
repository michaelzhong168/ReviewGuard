"""只读工具的参数校验和调度结果。"""

from dataclasses import dataclass
from enum import StrEnum

from pydantic import BaseModel, ConfigDict


class ToolArguments(BaseModel):
    """工具参数模型的基类。拒绝额外字段及隐式类型转换。"""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class ToolErrorCode(StrEnum):
    """可回传给模型的稳定错误码。"""

    UNKNOWN_TOOL = "unknown_tool"
    PERMISSION_DENIED = "permission_denied"
    INVALID_ARGUMENTS = "invalid_arguments"
    FILE_NOT_FOUND = "file_not_found"
    UNSUPPORTED_FILE = "unsupported_file"
    LINE_RANGE_OUT_OF_BOUNDS = "line_range_out_of_bounds"
    DEPENDENCY_UNAVAILABLE = "dependency_unavailable"
    OUTPUT_LIMIT = "output_limit"
    TIMEOUT = "timeout"
    EXECUTION_FAILED = "execution_failed"


@dataclass(frozen=True)
class ToolResult:
    """关联原始调用。成功携带文本及截断状态，失败仅携带错误码。"""

    call_id: str
    name: str
    content: str | None = None
    error: ToolErrorCode | None = None
    truncated: bool = False
