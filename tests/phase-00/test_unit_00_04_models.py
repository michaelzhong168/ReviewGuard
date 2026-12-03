"""验证工程底座的审查输入和输出模型。"""

import json

import pytest
from pydantic import BaseModel, ValidationError

from reviewguard.schemas.review import ReviewInput, ReviewOutput


@pytest.mark.parametrize(
    ("model", "payload"),
    [
        (ReviewInput, {"diff": "@@ -1 +1 @@\r\n-旧值\r\n+新值  \r\n"}),
        (ReviewInput, {"diff": ""}),
        (ReviewOutput, {"findings": ["  保留首尾空白  ", "另一条发现"]}),
        (ReviewOutput, {"findings": []}),
    ],
)
def test_review_models_round_trip(
    model: type[BaseModel], payload: dict[str, object]
) -> None:
    # 将审查输入和输出往返序列化，核对空列表和首尾空白都能原样还原。
    instance = model.model_validate(payload)
    serialized = instance.model_dump_json()

    assert instance.model_dump() == payload
    assert json.loads(serialized) == payload
    assert model.model_validate_json(serialized) == instance


@pytest.mark.parametrize(
    ("model", "payload", "location", "error_type"),
    [
        (ReviewInput, {}, ("diff",), "missing"),
        (ReviewInput, {"diff": 42}, ("diff",), "string_type"),
        (ReviewInput, {"diff": None}, ("diff",), "string_type"),
        (ReviewInput, {"diff": b"diff"}, ("diff",), "string_type"),
        (ReviewInput, {"diff": "", "extra": True}, ("extra",), "extra_forbidden"),
        (ReviewOutput, {}, ("findings",), "missing"),
        (ReviewOutput, {"findings": "发现"}, ("findings",), "list_type"),
        (ReviewOutput, {"findings": ("发现",)}, ("findings",), "list_type"),
        (ReviewOutput, {"findings": ["有效", 1]}, ("findings", 1), "string_type"),
        (ReviewOutput, {"findings": [""]}, ("findings", 0), "string_pattern_mismatch"),
        (
            ReviewOutput,
            {"findings": [" \t\n"]},
            ("findings", 0),
            "string_pattern_mismatch",
        ),
        (ReviewOutput, {"findings": [], "typo": []}, ("typo",), "extra_forbidden"),
    ],
)
def test_review_models_report_field_errors(
    model: type[BaseModel],
    payload: dict[str, object],
    location: tuple[str | int, ...],
    error_type: str,
) -> None:
    # 故意填错字段，核对校验错误能指出对应位置。
    with pytest.raises(ValidationError) as raised:
        model.model_validate(payload)

    assert [(error["loc"], error["type"]) for error in raised.value.errors()] == [
        (location, error_type)
    ]


@pytest.mark.parametrize(
    ("payload", "location", "error_type"),
    [
        ('{"findings": [}', (), "json_invalid"),
        ('{"findings": [false]}', ("findings", 0), "string_type"),
    ],
)
def test_review_output_reports_json_errors(
    payload: str, location: tuple[str | int, ...], error_type: str
) -> None:
    # 直接传入损坏的 JSON，确认异常能指向解析失败。
    with pytest.raises(ValidationError) as raised:
        ReviewOutput.model_validate_json(payload)

    assert [(error["loc"], error["type"]) for error in raised.value.errors()] == [
        (location, error_type)
    ]
