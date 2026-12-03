"""验收数据、评分、模型故障、紧凑证据和 Langfuse 脱敏。"""

import json
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from reviewguard.evaluation.dataset import Dataset, checkout, load_dataset
from reviewguard.evaluation.replay import replay
from reviewguard.evaluation.results import Artifact, compare, score, summarize
from reviewguard.evaluation.runner import evaluate
from reviewguard.observability.langfuse import LangfuseExporter


@pytest.fixture(scope="module")
def offline() -> Artifact:
    return evaluate(load_dataset())


def test_frozen_dataset_rejects_missing_labels_and_shifted_positions() -> None:
    dataset = load_dataset()
    clean = next(sample for sample in dataset.samples if not sample.references)
    with checkout(clean):
        pass

    raw = dataset.model_dump(mode="json")
    del raw["samples"][0]["references"]
    with pytest.raises(ValidationError, match="references"):
        Dataset.model_validate_json(json.dumps(raw))

    sample = dataset.samples[0]
    shifted = sample.references[0].model_copy(
        update={
            "location": sample.references[0].location.model_copy(
                update={"start_line": 99, "end_line": 99}
            )
        }
    )
    with (
        pytest.raises(ValueError, match="参考位置"),
        checkout(sample.model_copy(update={"references": (shifted,)})),
    ):
        pytest.fail("越界参考位置通过了校验")
    with (
        pytest.raises(ValueError, match="提交"),
        checkout(sample.model_copy(update={"head_commit": "0" * 40})),
    ):
        pytest.fail("提交不匹配通过了校验")


def test_four_modes_keep_fixed_snapshots_and_reduce_replay_usage(
    offline: Artifact,
) -> None:
    summary = summarize(offline)
    assert set(summary) == {"baseline", "agentic", "verified", "optimized"}
    assert summary["baseline"]["recall"] == pytest.approx(2 / 3)
    assert summary["baseline"]["tool_success_rate"] is None
    assert summary["optimized"]["recall"] == summary["verified"]["recall"] == 1
    assert summary["optimized"]["cited_evidence_coverage"] == 1
    assert (
        summary["optimized"]["known_total_tokens"]
        < summary["verified"]["known_total_tokens"]
    )
    assert summary["optimized"]["known_estimated_cost"] is None
    assert all(trial.status == "completed" for trial in offline.trials)
    assert len({trial.run_id for trial in offline.trials}) == 16


def test_duplicates_count_once_and_range_drift_is_diagnosable(
    offline: Artifact,
) -> None:
    truth = load_dataset().samples[0].references
    trial = offline.trials[0]
    (found,) = trial.findings
    shifted = found.model_copy(
        update={
            "location": found.location.model_copy(
                update={"start_line": 2, "end_line": 3}
            )
        }
    )
    row = score(trial.model_copy(update={"findings": (found, found, shifted)}), truth)
    assert row.matched == ("empty-division",)
    assert len(row.false_positives) == 2
    assert row.location_errors == (shifted,)
    assert not row.missed


def test_gate_detects_relocated_or_missing_evidence(offline: Artifact) -> None:
    reloaded = Artifact.model_validate_json(offline.model_dump_json())
    assert compare(offline, reloaded, gate=True) == []
    row = offline.trials[0]
    degraded = reloaded.model_copy(
        update={
            "trials": (
                row.model_copy(
                    update={"matched": (), "missed": ("empty-division",), "usage": None}
                ),
                *offline.trials[1:],
            )
        }
    )
    assert "baseline.fn" in compare(offline, degraded, gate=True)
    assert "baseline.missing_usage" in compare(offline, degraded, gate=True)
    with pytest.raises(ValueError, match="配置不一致"):
        compare(
            offline,
            reloaded.model_copy(
                update={
                    "config": reloaded.config.model_copy(
                        update={"model": "different-model"}
                    )
                }
            ),
            gate=True,
        )
    with pytest.raises(ValidationError, match="矩阵"):
        Artifact.model_validate_json(
            degraded.model_copy(
                update={"trials": offline.trials[:-1]}
            ).model_dump_json()
        )


def test_model_failure_and_langfuse_rejection_keep_other_samples(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed = []

    def transport(sample: str) -> httpx.MockTransport:
        if sample == "empty-guard":
            return httpx.MockTransport(
                lambda request: httpx.Response(
                    503,
                    json={"error": {"message": "sentinel-private-provider-response"}},
                )
            )
        return replay(sample)

    def export(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/public/otel/v1/traces"
        assert request.headers["x-langfuse-ingestion-version"] == "4"
        observed.append(json.loads(request.content))
        assert b"average.py" not in request.content
        assert b"sample" not in request.content
        assert b"sentinel" not in request.content
        return httpx.Response(200, json={"partialSuccess": {"rejectedSpans": "1"}})

    monkeypatch.setattr("reviewguard.evaluation.runner.replay", transport)
    with httpx.Client(transport=httpx.MockTransport(export)) as client:
        result = evaluate(
            load_dataset(),
            exporter=LangfuseExporter(
                client,
                base_url="https://otel.example.invalid",
                public_key="pk",
                secret_key="sk",
            ),
        )
    assert "sentinel" not in result.model_dump_json()
    assert len(observed) == len(result.trials) == 16
    for payload, trial in zip(observed, result.trials, strict=True):
        spans = payload["resourceSpans"][0]["scopeSpans"][0]["spans"]
        assert all(span["traceId"] == trial.run_id for span in spans)
        assert trial.telemetry == "unavailable"
        assert any(span["name"] == "review.model" for span in spans)
        if trial.sample == "empty-guard":
            assert trial.status == "failed"
            assert trial.usage is None
            assert trial.missed == ("empty-division",)
        else:
            assert trial.status == "completed"
    assert summarize(result)["baseline"]["failure_rate"] == 0.25


def test_cli_validates_benchmark_and_rejects_incompatible_results(
    offline: Artifact,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from reviewguard.evaluation.cli import main

    saved = tmp_path / "offline.json"
    saved.write_text(offline.model_dump_json(), encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["reviewguard-eval", "validate"])
    assert main() == 0
    assert json.loads(capsys.readouterr().out)["clean"] == 1
    monkeypatch.setattr(
        "sys.argv", ["reviewguard-eval", "gate", str(saved), str(saved)]
    )
    assert main() == 0
    assert json.loads(capsys.readouterr().out)["status"] == "passed"


def test_optimized_request_keeps_citable_code_and_references(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[tuple[str, dict]] = []

    def transport(sample: str) -> httpx.MockTransport:
        delegate = replay(sample)

        def respond(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            message = body["messages"][1]["content"]
            payload = json.loads(message)
            if sample == "localized-status" and "candidate" in payload:
                seen.append((message, payload))
            return delegate.handle_request(request)

        return httpx.MockTransport(respond)

    monkeypatch.setattr("reviewguard.evaluation.runner.replay", transport)
    evaluated = evaluate(load_dataset())
    assert len(seen) == 2
    ((full_text, full), (compact_text, compact)) = seen
    assert len(compact_text.encode()) < len(full_text.encode())
    assert full["candidate"] == compact["candidate"]
    assert [
        {key: item[key] for key in ("evidence_id", "location", "snippet")}
        for item in full["evidence"]
    ] == compact["evidence"]
    assert "处理中" in compact_text
    verified = [
        t
        for t in evaluated.trials
        if t.sample == "localized-status" and t.mode in ("verified", "optimized")
    ]
    assert all(t.findings[0].cited for t in verified)
