"""供 Phase 00 安装与适配器测试复用的离线夹具。"""

import os
import subprocess
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import httpx
import pytest
from openai import DefaultHttpxClient


def git(directory: Path, *args: str) -> bytes:
    return subprocess.check_output(
        ["git", *args],
        cwd=directory,
        env={
            "PATH": os.environ["PATH"],
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
        },
        stderr=subprocess.DEVNULL,
    )


@pytest.fixture
def repository_path(tmp_path: Path) -> Path:
    git(tmp_path, "init", "-q")
    git(tmp_path, "config", "user.name", "ReviewGuard Test")
    git(tmp_path, "config", "user.email", "test@example.invalid")
    (tmp_path / "sample.txt").write_text("before\n")
    git(tmp_path, "add", "sample.txt")
    git(tmp_path, "commit", "-qm", "initial")
    return tmp_path


@pytest.fixture
def transport(monkeypatch: pytest.MonkeyPatch) -> Mock:
    handle_request = Mock()

    def build_client(**kwargs: Any) -> httpx.Client:
        return DefaultHttpxClient(
            transport=httpx.MockTransport(handle_request), **kwargs
        )

    monkeypatch.setattr("reviewguard.models.bailian.DefaultHttpxClient", build_client)
    return handle_request


@pytest.fixture
def git_command(repository_path: Path) -> Callable[..., bytes]:
    return partial(git, repository_path)
