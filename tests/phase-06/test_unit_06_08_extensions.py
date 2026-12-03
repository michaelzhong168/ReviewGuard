"""从 CLI 用真实 Git、SQLite 与本机 MCP 服务验收扩展。"""

import json
import socket
import threading
import time
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest
from openai import DefaultAsyncHttpxClient
from typer.testing import CliRunner

from reviewguard.cli.main import app
from reviewguard.config.extensions import ExtensionConfigError, load_extensions
from reviewguard.schemas.review import ReviewReport


@pytest.fixture
def service() -> Iterator[tuple[str, dict, list[str]]]:
    behavior = {"available": True, "action": "ok"}
    methods: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            pass

        def do_POST(self) -> None:
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            method = request["method"]
            methods.append(method)
            if method == "initialize":
                result = {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {"tools": {}},
                }
            elif method == "notifications/initialized":
                assert self.headers["MCP-Protocol-Version"] == "2025-06-18"
                assert self.headers["Mcp-Session-Id"] == "fixture-session"
                self.send_response(202)
                self.end_headers()
                return
            elif method == "tools/list":
                result = {
                    "tools": [
                        {
                            "name": name,
                            "annotations": {"readOnlyHint": readonly},
                            "inputSchema": {"type": "object"},
                        }
                        for name, readonly in (
                            ("policy", behavior["available"]),
                            ("write", False),
                            ("unapproved", True),
                        )
                    ]
                }
            else:
                assert method == "tools/call"
                assert request["params"] == {"name": "policy", "arguments": {}}
                action = behavior["action"]
                if action == "disconnect":
                    self.connection.shutdown(socket.SHUT_RDWR)
                    return
                if action == "timeout":
                    time.sleep(2.2)
                    return
                result = {
                    "content": [
                        {
                            "type": "text",
                            "text": "external policy"
                            + {
                                "truncate": "x" * 2000,
                                "oversize": "x" * 40_000,
                            }.get(action, ""),
                        }
                    ]
                }
            body = json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result})
            self.send_response(200)
            if method == "initialize":
                self.send_header("Mcp-Session-Id", "fixture-session")
            if method == "tools/list":
                self.send_header("Content-Type", "text/event-stream")
                body = f"event: message\r\ndata: {body}\r\n\r\n"
            else:
                self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body.encode())

        def do_DELETE(self) -> None:
            assert self.headers["Mcp-Session-Id"] == "fixture-session"
            methods.append("DELETE")
            self.send_response(204)
            self.end_headers()

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.02}
        )
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/mcp", behavior, methods
        finally:
            server.shutdown()
            thread.join()


@pytest.fixture
def review(
    repository_path: Path,
    git_command: Callable[..., bytes],
    monkeypatch: pytest.MonkeyPatch,
):
    (repository_path / "queue.py").write_text("def enqueue():\n    return 0\n")
    (repository_path / "SKILL.md").write_text("unapproved repo instructions\n")
    git_command("add", ".")
    monkeypatch.chdir(repository_path)
    monkeypatch.setenv("DASHSCOPE_API_KEY", "offline-example")
    monkeypatch.setenv("LLM_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setattr("reviewguard.tools.semgrep.shutil.which", lambda _: None)
    received = []
    options = {
        "arguments": {},
        "before_call": lambda: None,
        "requested": "mcp_policy",
        "candidate": False,
    }

    def respond(request: httpx.Request) -> httpx.Response:
        data = json.loads(request.content)
        received.append(data)
        messages = data["messages"]
        tools = {tool["function"]["name"] for tool in data.get("tools", [])}
        assert "mcp_unapproved" not in tools and "mcp_write" not in tools
        if "mcp_policy" in tools and messages[-1]["role"] == "user":
            options["before_call"]()
            reply = {
                "finish_reason": "tool_calls",
                "message": {
                    "tool_calls": [
                        {
                            "id": "call-policy",
                            "type": "function",
                            "function": {
                                "name": options["requested"],
                                "arguments": json.dumps(options["arguments"]),
                            },
                        }
                    ]
                },
            }
        elif options["candidate"]:
            if messages[-1]["role"] == "user" and "evidence" in (
                user := json.loads(messages[-1]["content"])
            ):
                item = user["evidence"][0]
                assert item["snippet"] == "    return 0\n"
                assert not tools and "external policy" not in json.dumps(user)
                content = {
                    "verdict": "confirmed",
                    "reason": "Fixture",
                    "evidence_ids": [item["evidence_id"]],
                }
            else:
                content = {
                    "findings": [
                        {
                            "title": "Queue result",
                            "description": "Synthetic result",
                            "severity": "P2",
                            "trigger": "Call enqueue",
                            "impact": "Return zero",
                            "location": {
                                "path": "queue.py",
                                "side": "head",
                                "start_line": 2,
                                "end_line": 2,
                            },
                        }
                    ]
                }
            reply = {
                "finish_reason": "stop",
                "message": {"content": json.dumps(content)},
            }
        else:
            reply = {
                "finish_reason": "stop",
                "message": {"content": '{"findings": []}'},
            }
        return httpx.Response(
            200,
            json={
                "choices": [reply],
                "usage": {
                    "prompt_tokens": 20,
                    "completion_tokens": 5,
                    "total_tokens": 25,
                },
            },
        )

    monkeypatch.setattr(
        "reviewguard.models.bailian.DefaultAsyncHttpxClient",
        lambda **kwargs: DefaultAsyncHttpxClient(
            transport=httpx.MockTransport(respond), **kwargs
        ),
    )
    args = ["--staged", "--mode", "verified", "--format", "json"]

    def invoke(config: Path | None = None, *extra: str):
        received.clear()
        flags = ["--extensions", str(config)] if config else []
        result = CliRunner().invoke(app, [*args, *flags, *extra])
        assert result.exit_code in {0, 1}, (result.output, result.exception)
        report = ReviewReport.model_validate_json(result.stdout)
        return report, received[:]

    return invoke, options


def _manifest(
    path: Path,
    repository: Path,
    endpoint: str,
    *,
    skills: bool = False,
    rag: bool = False,
    mcp: bool = False,
) -> Path:
    path.write_text(
        f"repository = {json.dumps(str(repository.resolve()))}\n"
        f"enable_skills = {str(skills).lower()}\nenable_rag = {str(rag).lower()}\n"
        f"enable_mcp = {str(mcp).lower()}\n"
        'rules = ["input"]\n'
        '[[skills]]\nname = "python"\nsource = "approved/python"\n'
        'version = "1"\npaths = ["*.py"]\nrules = ["input"]\ntext = "Check enqueue."\n'
        '[[skills]]\nname = "swift"\nsource = "approved/swift"\n'
        'version = "1"\npaths = ["*.swift"]\ntext = "Swift reference."\n'
        '[[documents]]\nname = "queue"\nsource = "approved/queue.md"\n'
        'version = "2"\npaths = ["queue.py"]\ntext = "enqueue contract."\n'
        '[[documents]]\nname = "restricted"\nsource = "approved/restricted.md"\n'
        'version = "1"\npaths = ["private/*.py"]\ntext = "enqueue restricted scope."\n'
        f'[mcp]\nendpoint = "{endpoint}"\nversion = "3"\n'
        'tools = ["policy", "write", "missing"]\n'
    )
    return path


@pytest.mark.parametrize(
    "skills,rag,mcp",
    [
        (False, False, False),
        (True, False, False),
        (False, True, False),
        (False, False, True),
        (True, True, True),
    ],
)
def test_independent_and_combined(
    review,
    service,
    repository_path,
    skills,
    rag,
    mcp,
) -> None:
    invoke, _ = review
    endpoint, _, methods = service
    config = _manifest(
        repository_path.parent / "approved.toml",
        repository_path,
        endpoint,
        skills=skills,
        rag=rag,
        mcp=mcp,
    )
    report, requests = invoke(config)
    first = requests[0]["messages"]
    user = json.loads(first[-1]["content"])
    assert ("review_skills" in user) == skills
    assert ("reference_material" in user) == rag
    assert bool(methods) == mcp
    if not (skills or rag or mcp):
        baseline, baseline_requests = invoke()
        assert requests == baseline_requests
        assert report.context is baseline.context is None
        assert report.status == baseline.status == "completed"
        assert report.findings == baseline.findings and report.usage == baseline.usage
        return
    context = report.context
    assert context is not None
    assert tuple(item.name for item in context.external_sources) == (
        ("python",) * skills + ("queue",) * rag
    )
    assert context.reviewer_input_bytes == sum(
        len(message["content"].encode()) for message in first
    )
    assert context.reviewer_input_bytes <= context.reviewer_limit
    assert "external policy" not in report.model_dump_json()
    if mcp:
        assert methods.count("tools/call") == 1
        assert methods.count("DELETE") == 2
        assert context.diagnostics == (
            "mcp_unavailable:missing",
            "mcp_unavailable:write",
        )
        (call,) = context.external_calls
        assert (
            call.status == "ok" and 0 < call.output_bytes < 1024 and not call.truncated
        )
    assert report.status == "completed"


@pytest.mark.parametrize(
    ("action", "expected"),
    [
        ("deny", "permission_denied"),
        ("invalid", "invalid_arguments"),
        ("disconnect", "execution_failed"),
        ("timeout", "timeout"),
        ("unknown", None),
        ("truncate", "ok"),
        ("oversize", "output_limit"),
    ],
)
def test_mcp_failure_and_authorization(
    review,
    service,
    repository_path,
    action,
    expected,
) -> None:
    invoke, options = review
    endpoint, behavior, methods = service
    config = _manifest(
        repository_path.parent / "approved.toml", repository_path, endpoint, mcp=True
    )
    if action == "deny":
        options["before_call"] = lambda: behavior.update(available=False)
    elif action == "invalid":
        options["arguments"] = {"leak": "repository data"}
    elif action == "unknown":
        options["requested"] = "mcp_unapproved"
    else:
        behavior["action"] = action
    report, requests = invoke(config)
    assert report.context is not None
    if expected:
        (call,) = report.context.external_calls
        assert call.status == expected and len(requests) == 2
        assert (
            report.status == "partial" and report.issue.code == "tool_results_limited"
        )
        if action == "truncate":
            assert call.truncated and call.output_bytes == 1024
        else:
            assert call.output_bytes == 0
    else:
        assert report.context.external_calls == ()
        assert len(requests) == 1 and report.status == "failed"
    assert ("tools/call" in methods) == (
        action in {"disconnect", "timeout", "truncate", "oversize"}
    )


def test_rag_update_delete_and_degradation(
    review, repository_path, monkeypatch
) -> None:
    invoke, _ = review
    path = _manifest(
        repository_path.parent / "approved.toml",
        repository_path,
        "http://127.0.0.1:1/mcp",
        rag=True,
        mcp=True,
    )
    first, _ = invoke(path)
    assert first.context is not None
    assert "mcp_discovery_failed" in first.context.diagnostics
    path.write_text(
        path.read_text()
        .replace('version = "2"', 'version = "4"')
        .replace("enqueue contract.", "enqueue new contract.")
    )
    second, requests = invoke(path)
    assert second.context is not None
    (old,) = first.context.external_sources
    (new,) = second.context.external_sources
    assert (old.version, new.version) == ("2", "4") and old.digest != new.digest
    assert "new contract" in requests[0]["messages"][-1]["content"]
    path.write_text(
        path.read_text().replace('paths = ["queue.py"]', 'paths = ["retired.py"]')
    )
    third, _ = invoke(path)
    assert third.context is not None and not third.context.external_sources
    assert "rag_no_match" in third.context.diagnostics

    def unavailable(*_):
        import sqlite3

        raise sqlite3.OperationalError("synthetic failure")

    monkeypatch.setattr("reviewguard.context.extensions.retrieve", unavailable)
    fourth, _ = invoke(path)
    assert (
        fourth.context is not None
        and "rag_index_unavailable" in fourth.context.diagnostics
    )


def test_configuration_and_citation_budget(review, repository_path) -> None:
    invoke, _ = review
    path = _manifest(
        repository_path.parent / "approved.toml",
        repository_path,
        "http://127.0.0.1:1/mcp",
        skills=True,
    )
    settings = path.read_text()
    path.write_text(
        settings.replace(
            'rules = ["input"]', 'max_prompt_bytes = 384\nrules = ["input"]', 1
        ).replace("Check enqueue.", "check enqueue " * 400)
    )
    report, requests = invoke(path, "--advanced-context")
    assert report.context is not None
    (source,) = report.context.external_sources
    assert source.truncated and 0 < source.prompt_bytes <= 384
    assert "extension_input_budget" in report.context.diagnostics
    assert json.loads(requests[0]["messages"][-1]["content"])["review_skills"][0][
        "truncated"
    ]
    for invalid, message in (
        (settings.replace('source = "approved/python"\n', ""), "source"),
        (settings.replace('name = "swift"', 'name = "python"'), "名称重复"),
        (
            settings.replace("enable_mcp = false", "enable_mcp = true").split("[mcp]")[
                0
            ],
            "缺少配置 mcp",
        ),
        (settings.replace("127.0.0.1", "example.invalid"), "本机 HTTP"),
    ):
        path.write_text(invalid)
        with pytest.raises(ExtensionConfigError, match=message):
            load_extensions(path)
    path.write_text(
        settings.replace(str(repository_path.resolve()), "/unapproved/repository")
    )
    args = ["--staged", "--mode", "verified", "--extensions"]
    assert "未授权" in CliRunner().invoke(app, [*args, str(path)]).output
    local = repository_path / "extensions.toml"
    local.write_text(settings)
    assert "仓库之外" in CliRunner().invoke(app, [*args, str(local)]).output


def test_external_references_and_git_verification(
    review, service, repository_path
) -> None:
    invoke, options = review
    options["candidate"] = True
    endpoint, _, _ = service
    config = _manifest(
        repository_path.parent / "approved.toml",
        repository_path,
        endpoint,
        skills=True,
        rag=True,
        mcp=True,
    )
    baseline, _ = invoke()
    enriched, _ = invoke(config)
    assert enriched.status == baseline.status == "completed", (
        enriched.issue,
        baseline.issue,
    )
    assert enriched.findings == baseline.findings
    assert enriched.findings[0].verification == "confirmed"
    assert enriched.usage.total_tokens == 75 and baseline.usage.total_tokens == 50
    assert enriched.coverage == baseline.coverage
    assert len(enriched.context.external_sources) == 2
    assert enriched.context.external_calls[0].status == "ok"
