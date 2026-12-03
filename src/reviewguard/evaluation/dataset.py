"""版本化标签协议和固定 Git 快照装载。"""

import hashlib
import json
import os
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from reviewguard.schemas.review import (
    CommitRange,
    DiffSide,
    FindingLocation,
    ReviewRequest,
    Severity,
)
from reviewguard.tools.git import GitRepository

Identifier = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9-]{0,63}$")]
Commit = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{40}$")]
FileName = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]*\.py$")]


class Contract(BaseModel):
    """拒绝协议外字段，保留缺失字段的显式错误。"""

    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)


class Reference(Contract):
    """人工标注的变更位置、严重度与证据说明。"""

    id: Identifier
    location: FindingLocation
    severity: Severity
    evidence: str = Field(min_length=1)


class Sample(Contract):
    """独立的合成 Python 变更和已审阅标签，空元组表示无缺陷。"""

    id: Identifier
    category: Identifier
    language: Literal["python"]
    source: Literal["reviewguard-synthetic"]
    base_commit: Commit
    head_commit: Commit
    base: dict[FileName, str]
    head: dict[FileName, str]
    references: tuple[Reference, ...]


class Dataset(Contract):
    """冻结的数据、标签和位置匹配规则。"""

    schema_version: Literal["1.0"]
    dataset_version: Identifier
    label_version: Identifier
    matching: Literal["exact-location-and-severity-v1"]
    samples: tuple[Sample, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_labels(self) -> Self:
        """每个评分位置和参考身份在同一样本内唯一。"""
        if len({sample.id for sample in self.samples}) != len(self.samples):
            raise ValueError("样本 ID 重复")
        for sample in self.samples:
            ids = {reference.id for reference in sample.references}
            anchors = {
                (reference.location.model_dump_json(), reference.severity)
                for reference in sample.references
            }
            if len(ids) != len(sample.references) or len(anchors) != len(ids):
                raise ValueError(f"{sample.id} 的参考标签重复")
        return self

    @property
    def digest(self) -> str:
        """使用排序后的 JSON 计算配置对照身份。"""
        canonical = json.dumps(self.model_dump(mode="json"), sort_keys=True)
        return hashlib.sha256(canonical.encode()).hexdigest()


def _git(directory: Path, env: dict[str, str], *args: str) -> str:
    return (
        subprocess.run(
            ["git", "-C", str(directory), *args],
            env=env,
            capture_output=True,
            check=True,
            timeout=10,
        )
        .stdout.decode()
        .strip()
    )


def _commit_pair(directory: Path, sample: Sample) -> tuple[str, str]:
    env = {
        "PATH": os.environ.get("PATH", os.defpath),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_AUTHOR_NAME": "ReviewGuard",
        "GIT_AUTHOR_EMAIL": "eval@example.invalid",
        "GIT_COMMITTER_NAME": "ReviewGuard",
        "GIT_COMMITTER_EMAIL": "eval@example.invalid",
        "GIT_AUTHOR_DATE": "2026-01-01T00:00:00+00:00",
        "GIT_COMMITTER_DATE": "2026-01-01T00:00:00+00:00",
    }
    _git(
        directory,
        env,
        "init",
        "-q",
        "--object-format=sha1",
        "--template=",
        "-b",
        "eval",
    )
    commits = []
    for name, files in (("base", sample.base), ("head", sample.head)):
        for file in directory.glob("*.py"):
            file.unlink()
        for path, content in files.items():
            target = directory / path
            target.write_bytes(content.encode())
        _git(directory, env, "add", "-A")
        _git(directory, env, "commit", "-qm", name)
        commits.append(_git(directory, env, "rev-parse", "HEAD"))
    return commits[0], commits[1]


@contextmanager
def checkout(sample: Sample) -> Iterator[tuple[Path, ReviewRequest, int]]:
    """在临时仓库重建两次提交，校验身份及所有标注的变更行。"""
    with TemporaryDirectory(prefix="reviewguard-eval-") as temp:
        directory = Path(temp)
        base, head = _commit_pair(directory, sample)
        if (base, head) != (sample.base_commit, sample.head_commit):
            raise ValueError(f"{sample.id} 的提交与清单不符")
        captured = GitRepository(directory).capture_commits(base, head)
        changed = set()
        for file in captured.files:
            for hunk in file.hunks:
                for line in hunk.lines:
                    if line.base_line is None and file.head is not None:
                        changed.add((file.head.path, DiffSide.HEAD, line.head_line))
                    elif line.head_line is None and file.base is not None:
                        changed.add((file.base.path, DiffSide.BASE, line.base_line))
        if not changed:
            raise ValueError(f"{sample.id} 缺少变更行")
        for ref in sample.references:
            loc = ref.location
            if any(
                (loc.path, loc.side, line) not in changed
                for line in range(loc.start_line, loc.end_line + 1)
            ):
                raise ValueError(f"{sample.id}/{ref.id} 的参考位置未锚定变更行")
        request = ReviewRequest(
            repository_id=sample.id,
            source=CommitRange(kind="commits", base=base, head=head),
        )
        yield directory, request, len(changed)


def load_dataset(path: Path | None = None) -> Dataset:
    """加载自带基准或显式传入的合成样本文件。"""
    from importlib.resources import files

    source = path if path is not None else files(__package__).joinpath("benchmark.json")
    return Dataset.model_validate_json(source.read_bytes())
