"""Acquire a fixed GitHub PR snapshot without checking out repository files."""

import base64
import os
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from reviewguard.schemas.service import PullSnapshot
from reviewguard.tools.git import GitError


@contextmanager
def fetch_pull_snapshot(
    snapshot: PullSnapshot, token: str
) -> Iterator[tuple[Path, str]]:
    """Fetch from the base repository including GitHub's ref for fork PRs."""
    with TemporaryDirectory(prefix="reviewguard-pull-") as directory:
        root = Path(directory)
        auth = base64.b64encode(f"x-access-token:{token}".encode()).decode()
        env = {
            "PATH": os.defpath,
            "HOME": directory,
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_TERMINAL_PROMPT": "0",
        }

        def git(*args: str, fetch: bool = False) -> str:
            extra = (
                {
                    "GIT_CONFIG_COUNT": "2",
                    "GIT_CONFIG_KEY_0": "http.https://github.com/.extraheader",
                    "GIT_CONFIG_VALUE_0": f"Authorization: Basic {auth}",
                    "GIT_CONFIG_KEY_1": "http.followRedirects",
                    "GIT_CONFIG_VALUE_1": "false",
                }
                if fetch
                else {}
            )
            try:
                process = subprocess.run(
                    ["git", *args],
                    cwd=root,
                    env={**env, **extra},
                    check=True,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    timeout=90 if fetch else 10,
                )
                return process.stdout.decode("ascii").strip()
            except (OSError, subprocess.SubprocessError, UnicodeError):
                raise GitError("github_snapshot_unavailable") from None

        git("init", "--quiet", "--template=")
        git(
            "fetch",
            "--quiet",
            "--no-tags",
            "--no-recurse-submodules",
            f"https://github.com/{snapshot.repository}.git",
            snapshot.base_sha,
            f"+refs/pull/{snapshot.pull_number}/head:refs/reviewguard/head",
            fetch=True,
        )
        if git("rev-parse", "refs/reviewguard/head") != snapshot.head_sha:
            raise GitError("github_snapshot_changed")
        merge_bases = git(
            "merge-base", "--all", snapshot.base_sha, snapshot.head_sha
        ).splitlines()
        if len(merge_bases) != 1:
            raise GitError("github_snapshot_unavailable")
        yield root, merge_bases[0]
