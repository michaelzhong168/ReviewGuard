"""用真实 Git 提交和 SDK 离线传输验证 Phase 01 基线。"""

import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest
from typer.testing import CliRunner

from reviewguard.cli.main import app
from reviewguard.tools.git import GitRepository

FIXTURES = Path(__file__).resolve().parent / "fixtures"
CASES = {
    case["id"]: case
    for case in json.loads((FIXTURES / "cases.json").read_bytes())["cases"]
}
SCENARIO_MANIFEST = json.loads((FIXTURES / "scenarios.json").read_bytes())
MODEL = SCENARIO_MANIFEST["model"]
SCENARIOS = {item["id"]: item for item in SCENARIO_MANIFEST["scenarios"]}


def materialize(case_id: str, destination: Path) -> dict[str, str]:
    """通过使用者入口重建样本仓库。"""
    result = subprocess.check_output(
        [sys.executable, str(FIXTURES / "materialize.py"), case_id, str(destination)]
    )
    return json.loads(result)


def committed_line(repository: Path, commit: str, path: str, line: int) -> str:
    """从固定提交读取标注所在行。"""
    blob = subprocess.check_output(
        ["git", "show", f"{commit}:{path}"],
        cwd=repository,
        env={
            "PATH": os.environ["PATH"],
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
        },
    )
    return blob.decode("utf-8").splitlines()[line - 1]


@pytest.mark.parametrize("case_id", CASES)
def test_frozen_commits_and_label_locations(case_id: str, tmp_path: Path) -> None:
    # 重建冻结样本，核对提交哈希、标注行原文和标注所在的 Diff 侧别。
    case = CASES[case_id]
    destination = tmp_path / case_id
    revisions = materialize(case_id, destination)

    repository = GitRepository(destination)
    assert revisions == case["revisions"]
    assert repository.commit() == revisions["head"]
    assert repository.commit("HEAD^") == revisions["base"]
    assert repository.diff(revisions["head"], revisions["head"]) == b""
    diff = repository.diff(revisions["base"], revisions["head"]).decode("utf-8")
    assert diff
    assert repository.status() == b""

    label = case["label"]
    if label is None:
        return

    side = label["side"]
    assert label["line"] >= 1
    assert (
        committed_line(destination, revisions[side], label["path"], label["line"])
        == label["text"]
    )
    marker = "+" if side == "head" else "-"
    path_prefix = "+++ b/" if side == "head" else "--- a/"
    assert path_prefix + label["path"] in diff.splitlines()
    assert marker + label["text"] in diff.splitlines()

    related = label.get("related_evidence")
    if related:
        # 关联证据位于未修改文件，两侧提交都应能读到同一行。
        assert related["line"] >= 1
        for commit in revisions.values():
            assert (
                committed_line(destination, commit, related["path"], related["line"])
                == related["text"]
            )
        assert f"+++ b/{related['path']}" not in diff.splitlines()


@pytest.fixture
def runner(monkeypatch: pytest.MonkeyPatch) -> CliRunner:
    monkeypatch.setenv("DASHSCOPE_API_KEY", "phase-01-fixture-key")
    monkeypatch.setenv(
        "LLM_BASE_URL", "https://model.example.invalid/compatible-mode/v1"
    )
    monkeypatch.setenv("REVIEWGUARD_TIMEOUT_SECONDS", "2.5")
    return CliRunner()


def configure_transport(transport: Mock, scenario: dict) -> None:
    """从固定场景构建 SDK 响应或故障。"""
    if scenario.get("fault") == "read_timeout":
        transport.side_effect = httpx.ReadTimeout("fixture read timeout")
        return
    if scenario.get("fault") == "invalid_envelope":
        transport.return_value = httpx.Response(200, text="invalid envelope")
        return

    response = scenario["response"]
    content = json.dumps(response) if isinstance(response, dict) else response
    transport.return_value = httpx.Response(
        200,
        json={
            "choices": [{"finish_reason": "stop", "message": {"content": content}}],
            "usage": {"prompt_tokens": 64, "completion_tokens": 18, "total_tokens": 82},
        },
    )


@pytest.mark.parametrize(
    (
        "scenario_id",
        "status",
        "exit_code",
        "issue_stage",
        "issue_code",
        "finding_count",
    ),
    [
        ("located-finding", "completed", 0, None, None, 1),
        ("located-deletion", "completed", 0, None, None, 1),
        ("no-findings", "completed", 0, None, None, 0),
        ("unlocatable-finding", "partial", 1, "locate", "finding_location_invalid", 0),
        ("model-timeout", "failed", 1, "model", "model_timeout", 0),
        ("invalid-model-content", "failed", 1, "parse", "invalid_json", 0),
        ("invalid-http-envelope", "failed", 1, "model", "model_response_invalid", 0),
    ],
)
def test_cli_review_baseline(
    scenario_id: str,
    status: str,
    exit_code: int,
    issue_stage: str | None,
    issue_code: str | None,
    finding_count: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    runner: CliRunner,
    transport: Mock,
) -> None:
    # 以冻结提交和预设模型响应执行 CLI，对照预期状态、退出码与人工标注。
    scenario = SCENARIOS[scenario_id]
    destination = tmp_path / scenario["case"]
    revisions = materialize(scenario["case"], destination)
    configure_transport(transport, scenario)
    monkeypatch.chdir(destination)

    result = runner.invoke(
        app,
        [
            "--base",
            revisions["base"],
            "--head",
            revisions["head"],
            "--format",
            "json",
            "--model",
            MODEL,
        ],
    )

    assert result.exit_code == exit_code, result.exception or result.output
    report = json.loads(result.stdout)
    assert report["schema_version"] == "1.0"
    assert report["status"] == status
    assert report["snapshot"]["base_commit"] == revisions["base"]
    assert report["snapshot"]["head"]["commit_id"] == revisions["head"]
    assert len(report["findings"]) == finding_count
    if finding_count:
        # 用人工标注核对报告坐标，并回读对应提交确认坐标实际指向的文本。
        label = CASES[scenario["case"]]["label"]
        finding = report["findings"][0]
        assert finding["verification"] == "unverified"
        location = finding["location"]
        assert location == {
            "path": label["path"],
            "side": label["side"],
            "start_line": label["line"],
            "end_line": label["line"],
        }
        assert (
            committed_line(
                destination, revisions[label["side"]], label["path"], label["line"]
            )
            == label["text"]
        )
    if issue_stage is None:
        assert report["issue"] is None
        assert result.stderr == ""
    else:
        assert report["issue"]["stage"] == issue_stage
        assert report["issue"]["code"] == issue_code
        assert issue_code in result.stderr

    if "fault" not in scenario:
        assert report["usage"] == {
            "input_tokens": 64,
            "output_tokens": 18,
            "total_tokens": 82,
        }

    transport.assert_called_once()
    request = json.loads(transport.call_args.args[0].content)
    assert request["model"] == MODEL
    assert request["response_format"] == {"type": "json_object"}
    assert any(
        path in message["content"]
        for path in CASES[scenario["case"]]["after"]
        for message in request["messages"]
    )
    assert GitRepository(destination).status() == b""


def test_cli_empty_diff_skips_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    runner: CliRunner,
    transport: Mock,
) -> None:
    # 将同一提交用作 base 和 head，核对空差异报告无需密钥、调用或用量。
    destination = tmp_path / "fixture"
    head = materialize("retry-boundary", destination)["head"]
    monkeypatch.chdir(destination)
    monkeypatch.delenv("DASHSCOPE_API_KEY")

    result = runner.invoke(app, ["--base", head, "--head", head, "--format", "json"])

    assert result.exit_code == 0, result.exception or result.output
    report = json.loads(result.stdout)
    assert report["status"] == "empty_diff"
    assert report["findings"] == []
    assert report.get("usage") is None
    assert report["snapshot"]["head"]["commit_id"] == head
    assert result.stderr == ""
    transport.assert_not_called()
