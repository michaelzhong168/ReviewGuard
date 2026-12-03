"""供各 Phase 复用的临时 Git 仓库与 SDK 离线传输夹具。"""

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
    # 屏蔽全局与系统 Git 配置，避免开发机设置影响临时仓库。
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
    # 创建带初始提交的真实仓库，后续测试可构造各自的提交和工作区变更。
    git(tmp_path, "init", "-q")
    git(tmp_path, "config", "user.name", "ReviewGuard Test")
    git(tmp_path, "config", "user.email", "test@example.invalid")
    (tmp_path / "sample.txt").write_text("before\n")
    git(tmp_path, "add", "sample.txt")
    git(tmp_path, "commit", "-qm", "initial")
    return tmp_path


@pytest.fixture
def transport(monkeypatch: pytest.MonkeyPatch) -> Mock:
    # 仅替换同步 HTTP 传输，保留真实 SDK 的构造请求和解析响应过程。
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
