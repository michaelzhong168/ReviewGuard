"""通过固定 Git 样例和真实 SDK 传输验证高级上下文。"""

import json
import os
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest
from openai import DefaultAsyncHttpxClient
from typer.testing import CliRunner

from reviewguard.cli.main import app
from reviewguard.context.advanced import Fragment, _merge
from reviewguard.context.catalog import clear_context_cache, read_entry
from reviewguard.schemas.review import ReviewReport
from reviewguard.tools.git import GitRepository
from reviewguard.tools.git_diff import GitFileVersion
from reviewguard.tools.semgrep import scan_python
from reviewguard.tools.symbols import python_symbols


def test_advanced_context_against_same_snapshot(
    repository_path: Path,
    git_command: Callable[..., bytes],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """同一 Diff 上对照扩展来源、发现定位和两阶段正文用量。"""
    source = repository_path / "pkg"
    source.mkdir()
    script = source / "queue.py"
    fixed = "from .helper import push\n\n\ndef enqueue():\n    return push({})\n"
    script.write_text(fixed.format("0"))
    (source / "helper.py").write_text(
        "from .queue import enqueue\n\n"
        "def push(value):\n    return value\n\n"
        "def irrelevant():\n    return 0\n"
    )
    (source / "test_queue.py").write_text(
        "from .queue import enqueue\n\ndef test_enqueue():\n    assert enqueue()\n"
    )
    (source / "other.py").write_text("def push(value):\n    return 'same name'\n")
    (repository_path / ".env").write_text("SYNTHETIC_SECRET=old\n")
    git_command("add", ".")
    git_command("commit", "-qm", "base")
    script.write_text(fixed.format("1"))
    (repository_path / ".env").write_text("SYNTHETIC_SECRET=new\n")
    (repository_path / "firmware.bin").write_bytes(b"\x00binary")
    (repository_path / "generated").mkdir()
    (repository_path / "generated" / "example.py").write_text("x = 'generated'\n")
    bulk = repository_path / "bulk.txt"
    bulk.write_text("".join(f"changed-{index}\n" for index in range(46)))
    git_command("add", ".")
    git_command("commit", "-qm", "head")
    (source / "helper.py").write_text("uncommitted-content\n")
    monkeypatch.setattr("reviewguard.tools.semgrep.shutil.which", lambda _: None)
    monkeypatch.chdir(repository_path)
    monkeypatch.setenv("DASHSCOPE_API_KEY", "offline-example")
    monkeypatch.setenv("LLM_BASE_URL", "https://example.invalid/v1")
    captured = []

    def respond(request: httpx.Request) -> httpx.Response:
        data = json.loads(request.content)
        user = json.loads(data["messages"][-1]["content"])
        captured.append(
            (user, sum(len(msg["content"].encode()) for msg in data["messages"]))
        )
        if "diff_lines" in user:
            reply = {
                "findings": [
                    {
                        "title": "Changed queue default",
                        "description": "Queue value changed",
                        "severity": "P2",
                        "trigger": "enqueue",
                        "impact": "caller receives a different value",
                        "location": {
                            "path": "pkg/queue.py",
                            "side": "head",
                            "start_line": 5,
                            "end_line": 5,
                        },
                    }
                ]
            }
        else:
            evidence = user["evidence"][0]
            assert evidence["snippet"] == "    return push(1)\n"
            reply = {
                "verdict": "confirmed",
                "reason": "Fixed snapshot confirms the change",
                "evidence_ids": [evidence["evidence_id"]],
            }
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"finish_reason": "stop", "message": {"content": json.dumps(reply)}}
                ],
                "usage": {
                    "prompt_tokens": 23,
                    "completion_tokens": 7,
                    "total_tokens": 30,
                },
            },
        )

    monkeypatch.setattr(
        "reviewguard.models.bailian.DefaultAsyncHttpxClient",
        lambda **kwargs: DefaultAsyncHttpxClient(
            transport=httpx.MockTransport(respond), **kwargs
        ),
    )
    runner = CliRunner()
    args = [
        "--base",
        "HEAD^",
        "--head",
        "HEAD",
        "--mode",
        "verified",
        "--format",
        "json",
    ]
    baseline = runner.invoke(app, args)
    assert baseline.exit_code in {0, 1}, baseline.output
    checkpoint = repository_path.parent / f"{repository_path.name}.sqlite"
    enhanced = runner.invoke(
        app, [*args, "--advanced-context", "--checkpoint", str(checkpoint)]
    )
    assert enhanced.exit_code == 1, enhanced.output
    basic_report = ReviewReport.model_validate_json(baseline.stdout)
    report = ReviewReport.model_validate_json(enhanced.stdout)
    assert report.snapshot == basic_report.snapshot
    assert basic_report.context is None
    assert report.findings == basic_report.findings
    assert report.findings[0].verification == "confirmed"
    assert report.usage == basic_report.usage
    assert report.usage is not None and report.usage.total_tokens == 60
    context = report.context
    assert context is not None
    assert {"large_diff", "multiple_files"} == set(context.risk_signals)
    assert "semgrep_unavailable" in context.diagnostics
    assert {(item.path, item.decision) for item in context.files} >= {
        (".env", "sensitive_path"),
        ("firmware.bin", "binary"),
        ("generated/example.py", "generated_path"),
    }
    selected = {item.path for item in context.selected}
    assert {"pkg/helper.py", "pkg/test_queue.py"} <= selected
    assert "pkg/other.py" not in selected
    prompt, reviewer_bytes = captured[2]
    assert "SYNTHETIC_SECRET" not in json.dumps(prompt)
    assert "uncommitted-content" not in json.dumps(prompt)
    assert context.reviewer_input_bytes == reviewer_bytes <= context.reviewer_limit
    assert context.verifier_input_bytes == captured[3][1] <= context.verifier_limit

    resumed = runner.invoke(
        app,
        [
            "--checkpoint",
            str(checkpoint),
            "--resume",
            report.run_id,
            "--format",
            "json",
        ],
    )
    assert ReviewReport.model_validate_json(resumed.stdout) == report
    assert len(captured) == 4


def test_fixed_blob_cache_and_invalidations(
    repository_path: Path,
    git_command: Callable[..., bytes],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """相同仓库和版本复用数据，清理和提交变化触发重读。"""
    clear_context_cache()
    sample = repository_path / "sample.txt"
    sample.write_text("after\n")
    git_command("commit", "-qam", "head")
    repo = GitRepository(repository_path)
    diff = repo.capture_commits("HEAD^", "HEAD")
    (change,) = diff.files
    assert change.head is not None
    original = repo.snapshot_blob
    reads = []

    def read(snapshot, file):
        reads.append(file.object_id)
        return original(snapshot, file)

    monkeypatch.setattr(repo, "snapshot_blob", read)
    assert read_entry(repo, diff, "head", change.head).data == b"after\n"
    assert read_entry(repo, diff, "head", change.head).data == b"after\n"
    assert len(reads) == 1
    clear_context_cache()
    assert read_entry(repo, diff, "head", change.head).data == b"after\n"
    assert len(reads) == 2
    sample.write_text("new\n")
    git_command("commit", "-qam", "new version")
    updated = repo.capture_commits("HEAD^", "HEAD")
    assert updated.files[0].head is not None
    assert read_entry(repo, updated, "head", updated.files[0].head).data == b"new\n"
    assert len(reads) == 3


def test_tree_sitter_and_merge_keep_git_line_ranges() -> None:
    """非 ASCII Python 名称和重叠、相邻区间保留原始边界。"""
    symbols = python_symbols("def 计数():\n    return 1".encode())
    assert symbols is not None
    assert [(item.name, item.first, item.last) for item in symbols] == [("计数", 1, 2)]
    assert python_symbols(b"def x(:\n") is None
    assert _merge(
        [
            Fragment(5, 7, 1, ("symbol",)),
            Fragment(1, 5, 0, ("change",)),
            Fragment(8, 8, 2, ("test",)),
        ]
    ) == [Fragment(1, 7, 0, ("change", "symbol")), Fragment(8, 8, 2, ("test",))]


@pytest.mark.skipif(
    os.getenv("REVIEWGUARD_TEST_SEMGREP") != "1",
    reason="设置 REVIEWGUARD_TEST_SEMGREP=1 以运行固定版本扫描",
)
def test_semgrep_rule_maps_to_fixed_blob() -> None:
    """固定规则检出 Python 可变默认参数，保留真实 Git 行号。"""
    file = GitFileVersion("pkg/queue.py", "100644", "a" * 40)
    hits, status = scan_python(
        [(file, b"\ndef push(queue=[]):\n    return queue\n")],
        10,
    )
    assert status == "semgrep_completed"
    (hit,) = hits
    assert (hit.path, hit.object_id, hit.start_line, hit.end_line) == (
        file.path,
        file.object_id,
        2,
        3,
    )
