"""安装后的评测、校验及回归入口。"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

from reviewguard.evaluation.dataset import checkout, load_dataset
from reviewguard.evaluation.results import Artifact, Pricing, compare, summarize
from reviewguard.evaluation.runner import evaluate, langfuse
from reviewguard.tools.git import GitError


def _write(path: Path, result: Artifact) -> None:
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(result.model_dump_json(indent=2) + "\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main() -> int:
    """执行指定评测。回归状态 0 为通过、1 为退化、2 为输入或证据错误。"""
    parser = argparse.ArgumentParser(prog="reviewguard-eval")
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate", help="校验固定提交和样本标签")
    validate.add_argument("--dataset", type=Path)
    run = commands.add_parser("run", help="运行四种审查模式")
    run.add_argument("--dataset", type=Path)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--live", action="store_true")
    run.add_argument("--model")
    run.add_argument("--repetitions", type=int, default=1)
    run.add_argument("--timeout", type=float, default=30)
    run.add_argument("--pricing", type=Path)
    run.add_argument("--langfuse", action="store_true")
    inspect = commands.add_parser("summary", help="汇总评测指标")
    inspect.add_argument("artifact", type=Path)
    for name in ("compare", "gate"):
        check = commands.add_parser(name)
        check.add_argument("baseline", type=Path)
        check.add_argument("candidate", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "validate":
            dataset = load_dataset(args.dataset)
            for sample in dataset.samples:
                with checkout(sample):
                    pass
            result = {
                "dataset": dataset.dataset_version,
                "digest": dataset.digest,
                "samples": len(dataset.samples),
                "clean": sum(not s.references for s in dataset.samples),
            }
        elif args.command == "run":
            if not args.live and (args.model or args.pricing):
                parser.error("--model 和 --pricing 用于 --live")
            model = (
                (args.model or os.environ.get("LLM_MODEL", "")).strip()
                if args.live
                else "replay-v1"
            )
            if not model:
                parser.error("真实评测需要 --model 或 LLM_MODEL")
            pricing = (
                Pricing.model_validate_json(args.pricing.read_bytes())
                if args.pricing
                else None
            )
            with langfuse(args.langfuse) as exporter:
                artifact = evaluate(
                    load_dataset(args.dataset),
                    live=args.live,
                    model=model,
                    repetitions=args.repetitions,
                    timeout_seconds=args.timeout,
                    pricing=pricing,
                    exporter=exporter,
                )
            _write(args.output, artifact)
            result = summarize(artifact)
        elif args.command == "summary":
            result = summarize(Artifact.model_validate_json(args.artifact.read_bytes()))
        else:
            baseline = Artifact.model_validate_json(args.baseline.read_bytes())
            candidate = Artifact.model_validate_json(args.candidate.read_bytes())
            changes = compare(baseline, candidate, gate=args.command == "gate")
            if args.command == "gate":
                print(
                    json.dumps(
                        {
                            "status": "regressed" if changes else "passed",
                            "changes": changes,
                        }
                    )
                )
                return int(bool(changes))
            result = {
                "changes": changes,
                "configuration": candidate.config.model_dump(mode="json"),
                "baseline_implementation": baseline.implementation_digest,
                "candidate_implementation": candidate.implementation_digest,
                "baseline": summarize(baseline),
                "candidate": summarize(candidate),
            }
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (ValueError, OSError, GitError, subprocess.SubprocessError) as error:
        print(f"评测输入或运行环境错误（{type(error).__name__}）", file=sys.stderr)
        if type(error) is ValueError:
            print(str(error), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
