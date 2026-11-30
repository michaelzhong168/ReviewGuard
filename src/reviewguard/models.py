"""审查流程的最小输入输出契约。"""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, StringConstraints


class ReviewInput(BaseModel):
    """接收原始 diff 文本，空字符串表示没有变更。"""

    model_config = ConfigDict(strict=True, extra="forbid")

    diff: str


class ReviewOutput(BaseModel):
    """返回审查发现的文本列表，空列表表示没有发现。"""

    model_config = ConfigDict(strict=True, extra="forbid")

    findings: list[Annotated[str, StringConstraints(pattern=r"\S")]]
