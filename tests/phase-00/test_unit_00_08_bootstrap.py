"""从公开装配入口贯穿 Git 和百炼的离线调用。"""

import json
from pathlib import Path
from unittest.mock import Mock

import httpx

from reviewguard.bootstrap import build_review_resources


def test_assembled_resources_use_git_and_model_sdk(
    repository_path: Path, transport: Mock
) -> None:
    # 从公开装配入口创建资源，用真实 Git 和 SDK 传输替身跑通两个适配器。
    resources = build_review_resources(
        repository_path,
        overrides={
            "DASHSCOPE_API_KEY": "fake-key",
            "LLM_BASE_URL": "https://example.invalid/compatible-mode/v1",
        },
    )
    assert resources.repository.commit()
    assert resources.repository.status() == b""

    transport.return_value = httpx.Response(
        200,
        json={
            "choices": [{"finish_reason": "stop", "message": {"content": "ready"}}],
            "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
        },
    )
    result = resources.generate(model="qwen4-max", prompt="verify setup")
    assert result.text == "ready"
    assert result.usage is not None and result.usage.total_tokens == 3
    assert json.loads(transport.call_args.args[0].content)["model"] == "qwen4-max"
