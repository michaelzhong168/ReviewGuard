"""有界的本机 MCP Streamable HTTP 只读工具适配器。"""

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx

from reviewguard.config.extensions import Mcp
from reviewguard.schemas.tool import ToolArguments, ToolErrorCode
from reviewguard.tools.registry import ReadOnlyTool, ToolExecutionError

MCP_PERMISSION = "mcp_read"
MCP_TIMEOUT = 2.0
_PROTOCOL = "2025-06-18"
_MAX_RESPONSE = 32 * 1024


class _ProtocolError(ValueError):
    """响应不符合当前只读配置支持的协议边界。"""


class _EmptyArguments(ToolArguments):
    """MCP 服务只接收由适配器生成的空参数。"""


class _Session:
    def __init__(self, client: httpx.AsyncClient, endpoint: str) -> None:
        self.client = client
        self.endpoint = endpoint
        self.protocol = ""
        self.session_id: str | None = None
        self.request_id = 0

    def headers(self) -> dict[str, str]:
        headers = {"Accept": "application/json, text/event-stream"}
        if self.protocol:
            headers["MCP-Protocol-Version"] = self.protocol
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        return headers

    async def request(
        self, method: str, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        message: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            message["params"] = params
        notification = method == "notifications/initialized"
        if not notification:
            self.request_id += 1
            message["id"] = self.request_id
        async with self.client.stream(
            "POST", self.endpoint, json=message, headers=self.headers()
        ) as response:
            response.raise_for_status()
            if notification:
                if response.status_code != 202:
                    raise _ProtocolError()
                return {}
            if method == "initialize":
                session_id = response.headers.get("Mcp-Session-Id")
                if session_id is not None:
                    if not 1 <= len(session_id) <= 256 or any(
                        not 33 <= ord(char) <= 126 for char in session_id
                    ):
                        raise _ProtocolError()
                    self.session_id = session_id
            result = await self._read(response)
            if (
                not isinstance(result, dict)
                or result.get("jsonrpc") != "2.0"
                or type(result.get("id")) is not int
                or result["id"] != self.request_id
                or "error" in result
                or not isinstance(result.get("result"), dict)
            ):
                raise _ProtocolError()
            return result["result"]

    async def _read(self, response: httpx.Response) -> Any:
        content_type = response.headers.get("content-type", "").split(";")[0].strip()
        if content_type not in {"application/json", "text/event-stream"}:
            raise _ProtocolError()
        data = bytearray()
        size = 0
        async for chunk in response.aiter_raw():
            size += len(chunk)
            if size > _MAX_RESPONSE:
                raise ToolExecutionError(ToolErrorCode.OUTPUT_LIMIT)
            data.extend(chunk)
            if content_type == "text/event-stream":
                # 仅消费本次请求的响应，服务推送内容没有执行权限。
                while True:
                    lf, crlf = data.find(b"\n\n"), data.find(b"\r\n\r\n")
                    ends = [position for position in (lf, crlf) if position >= 0]
                    if not ends:
                        break
                    end = min(ends)
                    event = bytes(data[:end])
                    del data[: end + (4 if end == crlf else 2)]
                    fields = [
                        line[5:].lstrip(b" ")
                        for line in event.splitlines()
                        if line.startswith(b"data:")
                    ]
                    if fields:
                        candidate = json.loads(b"\n".join(fields))
                        if (
                            isinstance(candidate, dict)
                            and candidate.get("id") == self.request_id
                        ):
                            return candidate
        if content_type == "application/json":
            return json.loads(data)
        raise _ProtocolError()


@asynccontextmanager
async def _connect(config: Mcp) -> AsyncIterator[_Session]:
    async with httpx.AsyncClient(
        trust_env=False,
        follow_redirects=False,
        timeout=MCP_TIMEOUT,
        headers={"Accept-Encoding": "identity"},
    ) as client:
        session = _Session(client, config.endpoint)
        try:
            result = await session.request(
                "initialize",
                {
                    "protocolVersion": _PROTOCOL,
                    "capabilities": {},
                    "clientInfo": {"name": "ReviewGuard", "version": "0.6.0"},
                },
            )
            if result.get("protocolVersion") != _PROTOCOL:
                raise _ProtocolError()
            session.protocol = _PROTOCOL
            capabilities = result.get("capabilities")
            if not isinstance(capabilities, dict) or not isinstance(
                capabilities.get("tools"), dict
            ):
                raise _ProtocolError()
            await session.request("notifications/initialized")
            yield session
        finally:
            if session.session_id:
                try:
                    async with asyncio.timeout(0.15):
                        async with client.stream(
                            "DELETE", config.endpoint, headers=session.headers()
                        ):
                            pass
                except (TimeoutError, httpx.HTTPError):
                    pass


async def _available(session: _Session, config: Mcp) -> tuple[str, ...]:
    listed = (await session.request("tools/list")).get("tools")
    if not isinstance(listed, list):
        raise _ProtocolError()
    available = {}
    for entry in listed:
        if not isinstance(entry, dict):
            raise _ProtocolError()
        name = entry.get("name")
        if not isinstance(name, str) or name not in config.tools:
            continue
        if name in available:
            raise _ProtocolError()
        annotations = entry.get("annotations")
        schema = entry.get("inputSchema")
        available[name] = (
            isinstance(annotations, dict)
            and annotations.get("readOnlyHint") is True
            and isinstance(schema, dict)
            and schema.get("type") == "object"
            and schema.get("required", []) == []
            and schema.get("properties", {}) == {}
        )
    return tuple(sorted(name for name in available if available[name]))


async def discover(
    config: Mcp, timeout: float
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """仅公开管理员允许且已发现的只读能力，故障降级。"""
    try:
        async with asyncio.timeout(min(timeout, MCP_TIMEOUT)):
            async with _connect(config) as session:
                available = await _available(session, config)
    except (TimeoutError, httpx.TimeoutException):
        return (), ("mcp_discovery_timeout",)
    except ToolExecutionError as error:
        return (), (f"mcp_discovery_{error.code.value}",)
    except (httpx.HTTPError, ValueError, RecursionError):
        return (), ("mcp_discovery_failed",)
    return available, tuple(
        f"mcp_unavailable:{name}" for name in sorted(set(config.tools) - set(available))
    )


def readonly_tool(config: Mcp, name: str) -> ReadOnlyTool[_EmptyArguments]:
    """执行前重新发现能力，防止服务变更扩大权限。"""

    async def call(_: _EmptyArguments) -> AsyncIterator[str]:
        try:
            async with _connect(config) as session:
                if name not in await _available(session, config):
                    raise ToolExecutionError(ToolErrorCode.PERMISSION_DENIED)
                result = await session.request(
                    "tools/call", {"name": name, "arguments": {}}
                )
                content = result.get("content")
                if result.get("isError", False) is not False or not isinstance(
                    content, list
                ):
                    raise _ProtocolError()
                if not all(
                    isinstance(item, dict)
                    and item.get("type") == "text"
                    and isinstance(item.get("text"), str)
                    for item in content
                ):
                    raise _ProtocolError()
            yield "参考资料（外部 MCP，需使用 Git 证据独立复核）\n"
            for item in content:
                yield item["text"] + "\n"
        except httpx.TimeoutException:
            raise ToolExecutionError(ToolErrorCode.TIMEOUT) from None
        except (httpx.HTTPError, ValueError, RecursionError):
            raise ToolExecutionError(ToolErrorCode.EXECUTION_FAILED) from None

    return ReadOnlyTool(
        name=f"mcp_{name}",
        description=f"获取已批准的外部参考资料 {name}。只读取，无参数。",
        permission=MCP_PERMISSION,
        arguments=_EmptyArguments,
        handler=call,
        max_output_bytes=1024,
        timeout_seconds=MCP_TIMEOUT,
    )
