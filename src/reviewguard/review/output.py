"""将完整的模型输出解析为已校验的审查发现。"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from reviewguard.schemas.review import Finding, VerificationStatus


class ReviewOutputError(ValueError):
    """模型输出无效，诊断信息只含稳定分类和校验摘要。"""

    def __init__(
        self, code: Literal["invalid_json", "invalid_findings"], message: str
    ) -> None:
        super().__init__(message)
        self.code = code


class _FindingsPayload(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    findings: list[Finding]


def parse_findings(text: str) -> list[Finding]:
    """校验 JSON 对象内的完整发现列表，显式空数组表示无发现。

    JSON 或任意字段无效时抛出 ReviewOutputError。模型发现须处于待复核状态。
    """
    try:
        payload = _FindingsPayload.model_validate_json(text)
    except ValidationError as error:
        details = error.errors(
            include_url=False, include_context=False, include_input=False
        )
        if details[0]["type"] == "json_invalid":
            raise ReviewOutputError("invalid_json", "模型输出不是有效的 JSON") from None
        raise ReviewOutputError(
            "invalid_findings", f"模型发现未通过 {error.error_count()} 项字段校验"
        ) from None

    if any(
        finding.verification != VerificationStatus.UNVERIFIED
        for finding in payload.findings
    ):
        raise ReviewOutputError("invalid_findings", "模型发现必须处于待复核状态")
    return payload.findings
