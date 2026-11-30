"""通过 Git CLI 查询固定仓库，限制单次进程的时间与输出。"""

import math
import os
import selectors
import subprocess
from pathlib import Path
from time import monotonic


class GitError(RuntimeError):
    """Git 查询无法完成。"""


class GitRepositoryError(GitError):
    """指定位置没有可读的 Git 工作树。"""


class GitReferenceError(GitError):
    """指定引用无法解析为提交。"""


class GitTimeoutError(GitError):
    """单条 Git 命令超过时限。"""


class GitOutputLimitError(GitError):
    """单条 Git 命令的输出超过字节上限。"""


class GitRepository:
    """在指定目录定位工作树，公开只读状态、提交与差异查询。"""

    def __init__(
        self,
        directory: Path,
        *,
        timeout_seconds: float = 10,
        max_output_bytes: int = 8 * 1024 * 1024,
    ) -> None:
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("Git 超时必须为有限正数")
        if type(max_output_bytes) is not int or max_output_bytes < 1:
            raise ValueError("Git 输出上限必须为正整数")
        self._timeout_seconds = timeout_seconds
        self._max_output_bytes = max_output_bytes
        root = self._run(
            directory,
            "rev-parse",
            "--show-toplevel",
            failure=GitRepositoryError("指定位置没有可读的 Git 工作树"),
        )
        self._root = Path(os.fsdecode(root.removesuffix(b"\n")))

    @property
    def root(self) -> Path:
        """Git 工作树根目录。"""
        return self._root

    def status(self) -> bytes:
        """返回 Git porcelain v1 的 NUL 分隔记录，干净工作树返回空字节串。"""
        return self._run(
            self.root, "status", "--porcelain=v1", "-z", "--ignore-submodules=dirty"
        )

    def commit(self, reference: str = "HEAD") -> str:
        """将引用解析为完整提交对象 ID。"""
        result = self._run(
            self.root,
            "rev-parse",
            "--verify",
            "--end-of-options",
            f"{reference}^{{commit}}",
            failure=GitReferenceError("Git 引用无法解析为提交"),
        )
        return result.decode("ascii").strip()

    def diff(self, base: str, head: str) -> bytes:
        """读取两次提交间的补丁，内容相同则返回空字节串。"""
        base_commit, head_commit = self.commit(base), self.commit(head)
        return self._run(
            self.root,
            "diff",
            "--no-ext-diff",
            "--no-textconv",
            "--no-color",
            "--binary",
            "--submodule=short",
            base_commit,
            head_commit,
            "--",
        )

    def _run(
        self, directory: Path, *args: str, failure: GitError | None = None
    ) -> bytes:
        env = {
            name: value
            for name, value in os.environ.items()
            if not name.startswith("GIT_")
        }
        env.update(
            GIT_OPTIONAL_LOCKS="0",
            GIT_CONFIG_NOSYSTEM="1",
            GIT_CONFIG_GLOBAL=os.devnull,
            GIT_NO_LAZY_FETCH="1",
            GIT_ALLOW_PROTOCOL="",
        )
        deadline = monotonic() + self._timeout_seconds
        try:
            process = subprocess.Popen(
                ["git", "--no-pager", "-c", "core.fsmonitor=false", *args],
                cwd=directory,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
        except FileNotFoundError:
            if not directory.is_dir():
                raise GitRepositoryError("指定位置没有可读的 Git 工作树") from None
            raise GitError("无法启动 Git") from None
        except OSError:
            raise GitError("无法启动 Git") from None

        with process:
            assert process.stdout is not None
            try:
                data = bytearray()
                with selectors.DefaultSelector() as selector:
                    selector.register(process.stdout, selectors.EVENT_READ)
                    while True:
                        remaining = deadline - monotonic()
                        if remaining <= 0 or not selector.select(remaining):
                            raise GitTimeoutError("Git 查询超时")
                        chunk = os.read(
                            process.stdout.fileno(),
                            min(65536, self._max_output_bytes + 1 - len(data)),
                        )
                        if not chunk:
                            break
                        data.extend(chunk)
                        if len(data) > self._max_output_bytes:
                            raise GitOutputLimitError("Git 查询输出超过上限")
                if process.wait(timeout=max(0, deadline - monotonic())) != 0:
                    raise failure or GitError("Git 查询失败")
                return bytes(data)
            except subprocess.TimeoutExpired:
                raise GitTimeoutError("Git 查询超时") from None
            except OSError:
                raise GitError("无法读取 Git 查询结果") from None
            finally:
                if process.poll() is None:
                    process.kill()
