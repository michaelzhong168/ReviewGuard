"""从 Phase 01 固定样本重建带有基准和目标提交的 Git 仓库。"""

import argparse
import json
import os
import subprocess
from pathlib import Path

MANIFEST = Path(__file__).with_name("cases.json")


def materialize(
    destination: Path, before: dict[str, str], after: dict[str, str]
) -> dict[str, str]:
    """在新建目录重建样本提交，返回基准和目标 SHA-1。"""
    destination.mkdir(parents=True)
    # 固定提交元数据并隔离外部 Git 配置，使不同机器重建出相同的 SHA-1。
    env = {
        key: value for key, value in os.environ.items() if not key.startswith("GIT_")
    }
    env.update(
        GIT_CONFIG_GLOBAL=os.devnull,
        GIT_CONFIG_NOSYSTEM="1",
        GIT_ATTR_NOSYSTEM="1",
        GIT_AUTHOR_NAME="ReviewGuard Fixtures",
        GIT_AUTHOR_EMAIL="fixtures@example.invalid",
        GIT_AUTHOR_DATE="2026-01-01T00:00:00+00:00",
        GIT_COMMITTER_NAME="ReviewGuard Fixtures",
        GIT_COMMITTER_EMAIL="fixtures@example.invalid",
        GIT_COMMITTER_DATE="2026-01-01T00:00:00+00:00",
    )

    def git(*args: str) -> str:
        return subprocess.check_output(
            ["git", "-c", f"core.attributesfile={os.devnull}", *args],
            cwd=destination,
            env=env,
            text=True,
        ).strip()

    git(
        "init",
        "--quiet",
        "--template=",
        "--object-format=sha1",
        "--initial-branch=main",
    )
    revisions = {}
    for name, files in (("base", before), ("head", after)):
        if name == "head":
            # 先删除只存在于基准版本的文件，再将目标版本的内容写入工作区。
            for path in before.keys() - after.keys():
                (destination / path).unlink()
        for path, content in files.items():
            file = destination / path
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(content.encode("utf-8"))
            file.chmod(0o644)
        git("add", "--all", "--", ".")
        git("commit", "--quiet", "--message", name)
        revisions[name] = git("rev-parse", "HEAD")
    return revisions


def main() -> None:
    """重建指定样本并在标准输出给出已核对的提交。"""
    cases = {case["id"]: case for case in json.loads(MANIFEST.read_bytes())["cases"]}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=cases)
    parser.add_argument("destination", type=Path, help="新样本仓库的路径")
    args = parser.parse_args()

    case = cases[args.case]
    if args.destination.exists():
        parser.error("目标路径已存在，请指定新目录")
    revisions = materialize(args.destination, case["before"], case["after"])
    if revisions != case["revisions"]:
        parser.exit(1, "重建提交与冻结的 SHA-1 不一致\n")
    print(json.dumps(revisions))


if __name__ == "__main__":
    main()
