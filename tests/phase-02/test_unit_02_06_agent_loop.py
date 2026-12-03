"""从公开入口验收模型回合、只读调度和完成状态。"""

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from functools import partial
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest
from openai import DefaultAsyncHttpxClient

from reviewguard.agents import run_agent_loop
from reviewguard.bootstrap import build_review_tools
from reviewguard.config.settings import load_config
from reviewguard.models.bailian import generate_agent_turn
from reviewguard.review.output import ReviewOutputError
from reviewguard.schemas.model import AssistantMessage, ModelTurn, ToolCall
from reviewguard.schemas.tool import ToolArguments
from reviewguard.tools.git import GitRepository
from reviewguard.tools.registry import ReadOnlyTool, ToolRegistry
from reviewguard.tools.snapshot_files import READ_FILES_PERMISSION

SYSTEM = "审查合成变更并返回 findings JSON"
PROMPT = "核对 sample.txt 的改动"


def tool_reply(*calls: tuple[str, str, str]) -> dict:
    return {
        "finish_reason": "tool_calls",
        "message": {
            "content": None,
            "tool_calls": [
                {
                    "type": "function",
                    "id": call_id,
                    "function": {"name": name, "arguments": arguments},
                }
                for call_id, name, arguments in calls
            ],
        },
    }


def test_snapshot_read_round_trip(
    monkeypatch: pytest.MonkeyPatch,
    repository_path: Path,
    git_command: Callable[..., bytes],
) -> None:
    (repository_path / "sample.txt").write_text("after\n")
    git_command("add", "sample.txt")
    diff = GitRepository(repository_path).capture_staged()
    # 快照捕获后再改文件，模型只能看到暂存时的内容。
    (repository_path / "sample.txt").write_text("worktree only\n")
    registry = build_review_tools(diff, permissions=frozenset({READ_FILES_PERMISSION}))
    requests = []
    replies = iter(
        [
            tool_reply(
                ("read-1", "read_file", '{"path":"sample.txt","side":"head"}'),
                ("bad-1", "read_file", '{"path":123,"side":"head"}'),
            ),
            tool_reply(
                ("read-2", "read_file", '{"path":"sample.txt","side":"base"}'),
            ),
            {
                "finish_reason": "stop",
                "message": {
                    "content": json.dumps(
                        {
                            "findings": [
                                {
                                    "severity": "P2",
                                    "title": "预期标记被替换",
                                    "description": "固定读取 before 的调用方无法识别新标记。",
                                    "location": {
                                        "path": "sample.txt",
                                        "side": "head",
                                        "start_line": 1,
                                        "end_line": 1,
                                    },
                                    "verification": "unverified",
                                }
                            ]
                        }
                    )
                },
            },
        ]
    )

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [next(replies)]})

    def client(**kwargs: object) -> httpx.AsyncClient:
        return DefaultAsyncHttpxClient(transport=httpx.MockTransport(respond), **kwargs)

    monkeypatch.setattr("reviewguard.models.bailian.DefaultAsyncHttpxClient", client)
    config = load_config(
        overrides={
            "DASHSCOPE_API_KEY": "test-key",
            "LLM_BASE_URL": "https://test.example.invalid/compatible-mode/v1",
        }
    )
    result = asyncio.run(
        run_agent_loop(
            system_prompt=SYSTEM,
            prompt=PROMPT,
            model=partial(generate_agent_turn, config=config, model="test-model"),
            registry=registry,
            max_steps=3,
        )
    )

    assert result.status == "completed"
    assert result.findings is not None and len(result.findings) == 1
    (finding,) = result.findings
    assert finding.location.path == "sample.txt"
    assert finding.verification == "unverified"
    assert result.model_steps == 3
    first, second, third = requests
    assert first["messages"] == [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": PROMPT},
    ]
    assert first["tools"] == second["tools"] == third["tools"]
    definitions = {
        tool["function"]["name"]: tool["function"] for tool in first["tools"]
    }
    assert set(definitions) == {"read_file", "list_files"}
    assert definitions["read_file"]["parameters"]["properties"]["path"]
    assert second["messages"][:2] == first["messages"]
    assistant, head, bad = second["messages"][2:]
    assert assistant["role"] == "assistant"
    assert [call["id"] for call in assistant["tool_calls"]] == ["read-1", "bad-1"]
    assert json.loads(assistant["tool_calls"][0]["function"]["arguments"]) == {
        "path": "sample.txt",
        "side": "head",
    }
    assert (head["role"], head["tool_call_id"]) == ("tool", "read-1")
    content = json.loads(head["content"])
    assert "after" in content["content"]
    assert "worktree only" not in content["content"]
    assert not content["truncated"]
    assert (bad["role"], bad["tool_call_id"]) == ("tool", "bad-1")
    assert json.loads(bad["content"]) == {"error": "invalid_arguments"}
    assert third["messages"][:5] == second["messages"]
    base = third["messages"][-1]
    assert base["tool_call_id"] == "read-2"
    assert "before" in json.loads(base["content"])["content"]
    summary = result.history.summary()
    assert summary.tool_call_count == summary.tool_result_count == 3
    assert summary.pending_tool_call_count == 0
    assert summary.tool_error_counts == {"invalid_arguments": 1}


@pytest.mark.parametrize("content", ['{"findings":[]}', "invalid JSON"])
def test_no_tool_reply(content: str) -> None:
    model = AsyncMock(return_value=ModelTurn(AssistantMessage(content), "stop", None))
    run = run_agent_loop(
        system_prompt=SYSTEM,
        prompt=PROMPT,
        model=model,
        registry=ToolRegistry(permissions=frozenset()),
        max_steps=1,
    )
    if content == "invalid JSON":
        with pytest.raises(ReviewOutputError, match="JSON"):
            asyncio.run(run)
    else:
        result = asyncio.run(run)
        assert (result.status, result.findings, result.model_steps) == (
            "completed",
            (),
            1,
        )
        assert result.history.summary().tool_call_count == 0
    assert model.await_args.args[1] == ()


@pytest.mark.parametrize("outcome", ["empty", "failure", "forbidden"])
def test_repeated_calls_stop_at_limit(outcome: str) -> None:
    executions = 0

    async def read(_arguments: ToolArguments) -> AsyncIterator[str]:
        nonlocal executions
        executions += 1
        if outcome == "failure":
            raise RuntimeError("private detail")
        yield ""

    registry = ToolRegistry(
        permissions=frozenset() if outcome == "forbidden" else frozenset({"read"})
    )
    registry.register(
        ReadOnlyTool("read", "读取合成内容", "read", ToolArguments, read, 100, 1)
    )
    model = AsyncMock(
        return_value=ModelTurn(
            AssistantMessage(None, (ToolCall("same-id", "read", {}),)),
            "tool_calls",
            None,
        )
    )
    result = asyncio.run(
        run_agent_loop(
            system_prompt=SYSTEM,
            prompt=PROMPT,
            model=model,
            registry=registry,
            max_steps=3,
        )
    )
    assert (result.status, result.findings, result.model_steps) == (
        "step_limit",
        None,
        3,
    )
    assert model.await_count == 3
    summary = result.history.summary()
    assert summary.tool_call_count == 3
    assert summary.tool_result_count == 2
    assert summary.pending_tool_call_count == 1
    assert executions == (0 if outcome == "forbidden" else 2)
    expected_errors = {
        "empty": {},
        "failure": {"execution_failed": 2},
        "forbidden": {"permission_denied": 2},
    }
    assert summary.tool_error_counts == expected_errors[outcome]
    assert "private detail" not in result.history.model_dump_json()
    for previous_round, request in enumerate(model.await_args_list):
        history, definitions = request.args
        assert history.summary().tool_result_count == previous_round
        assert bool(definitions) == (outcome != "forbidden")
