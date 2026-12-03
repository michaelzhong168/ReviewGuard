"""离线供应商替身，让固定样本经过真正的 SDK 和审查入口。"""

import json

import httpx

# 固定响应独立于评分标签。跨文件场景在收到工具证据后才返回发现。
_LOCATIONS = {
    "empty-guard": ("average.py", "base", 2, "空列表会触发除零"),
    "label-contract": ("labels.py", "head", 1, "现有外部状态无法匹配"),
    "localized-status": ("display.py", "head", 2, "已就绪状态仍显示处理中"),
}


def replay(sample: str) -> httpx.MockTransport:
    """模拟有明确定义的供应商输出和可重复的 Token 用量。"""

    def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        messages = body["messages"]
        user = next(msg["content"] for msg in messages if msg["role"] == "user")
        payload = json.loads(user)
        if "candidate" in payload:
            reply = {
                "verdict": "confirmed",
                "reason": "固定样本中可核对触发条件与影响",
                "evidence_ids": [payload["evidence"][0]["evidence_id"]],
            }
        elif sample == "label-contract" and body.get("tools") and len(messages) == 2:
            return _response(
                messages,
                {
                    "tool_calls": [
                        {
                            "id": "read-consumer",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": json.dumps(
                                    {
                                        "path": "consumer.py",
                                        "side": "head",
                                        "start_line": 1,
                                        "end_line": 6,
                                    }
                                ),
                            },
                        }
                    ],
                },
                finish="tool_calls",
            )
        elif sample not in _LOCATIONS or (
            sample == "label-contract"
            and "upstream service" not in json.dumps(messages)
        ):
            reply = {"findings": []}
        else:
            path, side, line, title = _LOCATIONS[sample]
            reply = {
                "findings": [
                    {
                        "title": title,
                        "description": title,
                        "severity": "P2",
                        "trigger": "使用变更前支持的输入",
                        "impact": title,
                        "location": {
                            "path": path,
                            "side": side,
                            "start_line": line,
                            "end_line": line,
                        },
                    }
                ]
            }
        return _response(messages, {"content": json.dumps(reply, ensure_ascii=False)})

    return httpx.MockTransport(respond)


def _response(
    messages: list[dict], message: dict, *, finish: str = "stop"
) -> httpx.Response:
    # 仅用于离线回归的固定字节量近似，无法用于实际费用估算。
    input_tokens = (
        sum(len((msg.get("content") or "").encode()) for msg in messages) // 4
    )
    output_tokens = len(json.dumps(message, ensure_ascii=False).encode()) // 4
    return httpx.Response(
        200,
        json={
            "choices": [{"finish_reason": finish, "message": message}],
            "usage": {
                "prompt_tokens": input_tokens,
                "completion_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
            },
        },
    )
