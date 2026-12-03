"""通过 Git CLI 查询固定仓库，限制单次进程的时间与输出。"""

import math
import os
import selectors
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from threading import Event
from time import monotonic
from types import MappingProxyType
from typing import BinaryIO

from reviewguard.schemas.review import CommitSnapshot
from reviewguard.tools.git_diff import (
    DiffSkipReason,
    FileDiff,
    GitDiff,
    GitFileVersion,
    LocalSnapshot,
    _parse_diff,
)


class GitError(RuntimeError):
    """Git 查询无法完成。"""


class GitRepositoryError(GitError):
    """指定位置没有可读的 Git 工作树。"""


class GitReferenceError(GitError):
    """指定引用无法解析为提交。"""


class GitTimeoutError(GitError):
    """单条 Git 命令超过时限。"""


class GitCancelledError(GitError):
    """当前查询已收到线程取消信号。"""


class GitOutputLimitError(GitError):
    """单条 Git 命令的输出超过字节上限。"""


class GitSnapshotChangedError(GitError):
    """采集期间输入发生变化，调用方可重新采集。"""


class GitIndexError(GitError):
    """暂存区不能生成快照，例如含有未解决的合并冲突。"""


@dataclass(frozen=True)
class _IndexFile:
    path: Path
    data: bytes
    mtime_ns: int


class GitRepository:
    """在指定目录定位工作树，公开只读状态、提交与差异查询。

    timeout_seconds 限制单条命令。可选的 total_timeout_seconds 从定位
    工作树之前起算，并限制当前实例执行的所有命令。
    cancel_event 可中止后台线程中的 Git 查询。
    """

    def __init__(
        self,
        directory: Path,
        *,
        timeout_seconds: float = 10,
        max_output_bytes: int = 8 * 1024 * 1024,
        total_timeout_seconds: float | None = None,
        cancel_event: Event | None = None,
    ) -> None:
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("Git 超时必须为有限正数")
        if type(max_output_bytes) is not int or max_output_bytes < 1:
            raise ValueError("Git 输出上限必须为正整数")
        if total_timeout_seconds is not None and (
            not math.isfinite(total_timeout_seconds) or total_timeout_seconds <= 0
        ):
            raise ValueError("Git 采集总超时必须为有限正数")
        self._deadline = (
            monotonic() + total_timeout_seconds
            if total_timeout_seconds is not None
            else None
        )
        self._cancel_event = cancel_event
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

    def capture_commits(self, base: str, head: str) -> GitDiff:
        """固定两个显式引用并比较提交，引用无效时抛出 GitReferenceError。"""
        return self._capture_commits(self.commit(base), self.commit(head))

    def capture_branch(self, base: str, head: str = "HEAD") -> GitDiff:
        """比较唯一 merge base 与目标提交。没有唯一公共基准时抛出 GitReferenceError。"""
        base_commit, head_commit = self.commit(base), self.commit(head)
        error = GitReferenceError("Git 提交没有唯一的合并基准")
        ancestors = (
            self._run(
                self.root,
                "merge-base",
                "--all",
                base_commit,
                head_commit,
                failure=error,
            )
            .decode("ascii")
            .splitlines()
        )
        if len(ancestors) != 1:
            raise error
        return self._capture_commits(ancestors[0], head_commit)

    def capture_staged(self) -> GitDiff:
        """比较 HEAD 与暂存区，HEAD 或 index 在采集期间变化时要求重采。"""
        return self._capture_local(self.commit())

    def capture_unstaged(self) -> GitDiff:
        """比较 index 与已跟踪工作区内容，排除尚未纳入 index 的文件。"""
        head = self._optional_head()
        result = self._capture_local(None)
        if self._optional_head() != head:
            raise GitSnapshotChangedError("Git HEAD 已变化，请重新采集")
        return replace(result, worktree_history_head=head)

    def _optional_head(self) -> CommitSnapshot | None:
        try:
            return CommitSnapshot(kind="commit", commit_id=self.commit())
        except GitReferenceError:
            return None

    def snapshot_history(
        self,
        head: CommitSnapshot,
        *,
        base: CommitSnapshot | None,
        path: str | None,
        limit: int,
    ) -> tuple[tuple[str, str], ...]:
        """返回固定提交范围内的提交 ID 和标题，可用字面路径缩小范围。"""
        revision = (
            head.commit_id if base is None else f"{base.commit_id}..{head.commit_id}"
        )
        output = self._run(
            self.root,
            "--no-replace-objects",
            "--literal-pathspecs",
            "log",
            "--no-show-signature",
            "--no-notes",
            "--no-decorate",
            "--no-color",
            "--encoding=UTF-8",
            "--topo-order",
            "--format=%H%x00%s",
            "-z",
            f"--max-count={limit}",
            revision,
            "--",
            *((path,) if path is not None else ()),
        )
        fields = output.split(b"\0")[:-1]
        return tuple(
            (commit.decode("ascii"), subject.decode("utf-8", errors="replace"))
            for commit, subject in zip(fields[::2], fields[1::2], strict=True)
        )

    def snapshot_files(
        self, snapshot: CommitSnapshot | LocalSnapshot
    ) -> tuple[GitFileVersion, ...]:
        """列出同一仓库捕获的版本中的叶条目，保留 Git 模式。"""
        if isinstance(snapshot, LocalSnapshot):
            return snapshot.files
        return tuple(self._tree_files(self.root, snapshot.commit_id))

    def snapshot_blob(
        self, snapshot: CommitSnapshot | LocalSnapshot, file: GitFileVersion
    ) -> bytes:
        """读取调用方从快照清单中选中的普通文件，不应用过滤器。"""
        if (
            isinstance(snapshot, LocalSnapshot)
            and file.object_id in snapshot.worktree_blobs
        ):
            return snapshot.worktree_blobs[file.object_id]
        return self._run(
            self.root, "--no-replace-objects", "cat-file", "blob", file.object_id
        )

    def _capture_commits(self, base: str, head: str) -> GitDiff:
        files = ()
        if base != head:
            with self._snapshot_repository() as scratch:
                self._restore_attributes(scratch, head)
                files = self._diff_files(scratch, base, head)
        return GitDiff(
            CommitSnapshot(kind="commit", commit_id=base),
            CommitSnapshot(kind="commit", commit_id=head),
            files,
            self.root,
        )

    def _diff_files(
        self, directory: Path, base: str, head: str, *, worktree: Path | None = None
    ) -> tuple[FileDiff, ...]:
        worktree_args = (f"--work-tree={worktree}",) if worktree is not None else ()
        output = self._run(
            directory,
            *worktree_args,
            "--no-replace-objects",
            "-c",
            "diff.suppressBlankEmpty=false",
            "diff",
            "--raw",
            "-z",
            "--patch",
            "--no-abbrev",
            "--no-ext-diff",
            "--no-textconv",
            "--no-color",
            "--no-relative",
            "--ignore-submodules=none",
            "--submodule=short",
            "--find-renames=50%",
            "-l1000",
            "--diff-algorithm=myers",
            "--no-indent-heuristic",
            "--unified=3",
            "--src-prefix=a/",
            "--dst-prefix=b/",
            "--output-indicator-new=+",
            "--output-indicator-old=-",
            "--output-indicator-context= ",
            "-O",
            os.devnull,
            base,
            head,
            "--",
        )
        try:
            return _parse_diff(output)
        except (IndexError, StopIteration, ValueError):
            raise GitError("无法解析 Git 差异") from None

    @contextmanager
    def _snapshot_repository(self) -> Iterator[Path]:
        object_format = (
            self._run(self.root, "rev-parse", "--show-object-format")
            .decode("ascii")
            .strip()
        )
        objects_path = self._git_path("objects")
        try:
            with TemporaryDirectory(prefix="reviewguard-git-") as temp:
                scratch = Path(temp)
                self._run(
                    scratch,
                    "init",
                    "--quiet",
                    "--template=",
                    f"--object-format={object_format}",
                )
                git_dir = scratch / ".git"
                link = git_dir / "reviewguard-source-objects"
                link.symlink_to(objects_path, target_is_directory=True)
                (git_dir / "objects/info/alternates").write_text(
                    "../reviewguard-source-objects\n", encoding="ascii"
                )
                yield scratch
        except OSError:
            raise GitError("无法读取或写入 Git 快照文件") from None

    def _restore_attributes(self, directory: Path, tree: str) -> None:
        remaining = self._max_output_bytes
        self._run(directory, "read-tree", tree)
        attributes = self._run(
            directory, "ls-files", "--stage", "-z", "--", ":(glob)**/.gitattributes"
        )
        for record in attributes.split(b"\0")[:-1]:
            metadata, filename = record.split(b"\t", 1)
            mode, object_id, _ = metadata.decode("ascii").split()
            path = Path(os.fsdecode(filename))
            if mode not in {"100644", "100755"}:
                continue
            if path.is_absolute() or any(
                part.casefold() in {"..", ".git"} for part in path.parts
            ):
                raise GitError("Git 属性文件路径无效")
            data = self._run(directory, "cat-file", "blob", object_id)
            remaining -= len(data)
            if remaining < 0:
                raise GitOutputLimitError("Git 属性内容超过上限")
            target = directory / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)

    def _read_info_attributes(self, path: Path) -> bytes | None:
        try:
            with path.open("rb") as source:
                data = source.read(self._max_output_bytes + 1)
        except FileNotFoundError:
            return None
        if len(data) > self._max_output_bytes:
            raise GitOutputLimitError("Git 属性内容超过上限")
        return data

    def _capture_local(self, base_commit: str | None) -> GitDiff:
        index_path = self._git_path("index")
        index = self._read_index(index_path)
        with self._snapshot_repository() as scratch:
            git_dir = scratch / ".git"
            self._restore_index(git_dir, index)
            index_tree = self._write_tree(scratch)
            if base_commit is not None:
                self._restore_attributes(scratch, index_tree)
                files = self._diff_files(scratch, base_commit, index_tree)
                result = GitDiff(
                    CommitSnapshot(kind="commit", commit_id=base_commit),
                    self._local_snapshot(scratch, index_tree),
                    files,
                )
            elif not index:
                empty = self._local_snapshot(scratch, index_tree)
                result = GitDiff(empty, empty, ())
            else:
                attributes_path = self._git_path("info/attributes")
                attributes = self._read_info_attributes(attributes_path)
                if attributes is not None:
                    (git_dir / "info").mkdir(exist_ok=True)
                    (git_dir / "info/attributes").write_bytes(attributes)
                worktree_options = self._worktree_options()
                head_tree = self._worktree_tree(scratch, index, worktree_options)
                files = self._diff_files(
                    scratch, index_tree, head_tree, worktree=self.root
                )
                files = self._skip_worktree_filters(scratch, files)
                result = GitDiff(
                    self._local_snapshot(scratch, index_tree),
                    self._local_snapshot(scratch, head_tree, files),
                    files,
                )
                if (
                    self._worktree_tree(scratch, index, worktree_options) != head_tree
                    or self._read_info_attributes(attributes_path) != attributes
                ):
                    raise GitSnapshotChangedError("Git 工作区已变化，请重新采集")
            if self._read_index(index_path) != index:
                raise GitSnapshotChangedError("Git 暂存区已变化，请重新采集")
            if base_commit is not None:
                error = GitSnapshotChangedError("Git HEAD 已变化，请重新采集")
                try:
                    current_head = self.commit()
                except GitReferenceError:
                    raise error from None
                if current_head != base_commit:
                    raise error
            return replace(result, repository_root=self.root)

    def _git_path(self, name: str) -> Path:
        value = self._run(
            self.root, "rev-parse", "--path-format=absolute", "--git-path", name
        )
        return Path(os.fsdecode(value.removesuffix(b"\n")))

    def _read_index(self, path: Path) -> tuple[_IndexFile, ...]:
        files: list[_IndexFile] = []
        remaining = self._max_output_bytes
        # split index 的共享文件由 Git 读取时可能刷新时间戳，仅在临时库读取。
        try:
            if not path.exists():
                return ()
            for index_path in (path, *sorted(path.parent.glob("sharedindex.*"))):
                with index_path.open("rb") as source:
                    data = source.read(remaining + 1)
                    files.append(
                        _IndexFile(
                            index_path, data, os.fstat(source.fileno()).st_mtime_ns
                        )
                    )
                remaining -= len(data)
                if remaining < 0:
                    raise GitOutputLimitError("Git 暂存区大小超过上限")
        except FileNotFoundError:
            raise GitSnapshotChangedError("Git 暂存区已变化，请重新采集") from None
        except OSError:
            raise GitIndexError("无法读取 Git 暂存区") from None
        return tuple(files)

    @staticmethod
    def _restore_index(git_dir: Path, index: tuple[_IndexFile, ...]) -> None:
        for entry in index:
            target = git_dir / entry.path.name
            target.write_bytes(entry.data)
            os.utime(target, ns=(entry.mtime_ns, entry.mtime_ns))

    def _write_tree(self, directory: Path) -> str:
        return (
            self._run(
                directory,
                "write-tree",
                failure=GitIndexError(
                    "Git 暂存区无法生成快照，请检查是否有未解决的冲突"
                ),
            )
            .decode("ascii")
            .strip()
        )

    def _worktree_options(self) -> tuple[str, ...]:
        options: list[str] = []
        for key, default in (
            ("core.filemode", "true"),
            ("core.symlinks", "true"),
            ("core.autocrlf", "false"),
            ("core.eol", "native"),
            ("core.ignorecase", "false"),
        ):
            value = self._run(
                self.root, "config", f"--default={default}", "--get", key
            ).removesuffix(b"\n")
            options.extend(("-c", f"{key}={os.fsdecode(value)}"))
        return tuple(options)

    def _worktree_tree(
        self, directory: Path, index: tuple[_IndexFile, ...], options: tuple[str, ...]
    ) -> str:
        self._restore_index(directory / ".git", index)
        self._run(
            directory,
            f"--work-tree={self.root}",
            *options,
            "add",
            "--update",
        )
        return self._write_tree(directory)

    def _skip_worktree_filters(
        self, directory: Path, files: tuple[FileDiff, ...]
    ) -> tuple[FileDiff, ...]:
        paths = [file.head.path for file in files if file.head is not None]
        if not paths:
            return files
        with TemporaryFile() as source:
            source.write(b"".join(os.fsencode(path) + b"\0" for path in paths))
            source.seek(0)
            records = self._run(
                directory,
                f"--work-tree={self.root}",
                "check-attr",
                "-z",
                "--stdin",
                "filter",
                stdin=source,
            ).split(b"\0")[:-1]
        filtered = {
            os.fsdecode(path)
            for path, _, value in zip(
                records[::3], records[1::3], records[2::3], strict=True
            )
            if value not in {b"unspecified", b"unset", b"set"}
        }
        return tuple(
            replace(file, hunks=(), skip_reason=DiffSkipReason.FILTER)
            if file.head is not None and file.head.path in filtered
            else file
            for file in files
        )

    def _tree_files(self, directory: Path, tree: str) -> Iterator[GitFileVersion]:
        for record in self._run(
            directory, "--no-replace-objects", "ls-tree", "-r", "-z", tree
        ).split(b"\0")[:-1]:
            metadata, path = record.split(b"\t", 1)
            mode, _, object_id = metadata.decode("ascii").split()
            yield GitFileVersion(os.fsdecode(path), mode, object_id)

    def _local_snapshot(
        self, directory: Path, tree: str, changed_files: tuple[FileDiff, ...] = ()
    ) -> LocalSnapshot:
        files = tuple(self._tree_files(directory, tree))
        blobs: dict[str, bytes] = {}
        remaining = self._max_output_bytes
        for change in changed_files:
            head = change.head
            if (
                head is None
                or change.skip_reason is DiffSkipReason.FILTER
                or head.mode == "160000"
                or head.object_id in blobs
                or (change.base is not None and head.object_id == change.base.object_id)
            ):
                continue
            data = self._run(directory, "cat-file", "blob", head.object_id)
            remaining -= len(data)
            if remaining < 0:
                raise GitOutputLimitError("Git 工作区快照内容超过上限")
            blobs[head.object_id] = data
        return LocalSnapshot(tree, files, MappingProxyType(blobs))

    def _run(
        self,
        directory: Path,
        *args: str,
        failure: GitError | None = None,
        stdin: BinaryIO | int = subprocess.DEVNULL,
    ) -> bytes:
        env = {
            name: value
            for name, value in os.environ.items()
            if not name.startswith("GIT_")
        }
        env.update(
            GIT_OPTIONAL_LOCKS="0",
            GIT_CONFIG_NOSYSTEM="1",
            GIT_ATTR_NOSYSTEM="1",
            GIT_CONFIG_GLOBAL=os.devnull,
            GIT_NO_LAZY_FETCH="1",
            GIT_ALLOW_PROTOCOL="",
            LC_ALL="C",
        )
        now = monotonic()
        deadline = now + self._timeout_seconds
        if self._deadline is not None:
            deadline = min(deadline, self._deadline)

        def wait_interval() -> float:
            if self._cancel_event is not None and self._cancel_event.is_set():
                raise GitCancelledError("Git 查询已取消")
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise GitTimeoutError("Git 查询超时")
            return remaining if self._cancel_event is None else min(remaining, 0.05)

        if deadline <= now:
            raise GitTimeoutError("Git 采集已到期")
        wait_interval()
        try:
            process = subprocess.Popen(
                [
                    "git",
                    "--no-pager",
                    "-c",
                    "core.fsmonitor=false",
                    "-c",
                    f"core.attributesfile={os.devnull}",
                    *args,
                ],
                cwd=directory,
                env=env,
                stdin=stdin,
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
                        if not selector.select(wait_interval()):
                            continue
                        chunk = os.read(
                            process.stdout.fileno(),
                            min(65536, self._max_output_bytes + 1 - len(data)),
                        )
                        if not chunk:
                            break
                        data.extend(chunk)
                        if len(data) > self._max_output_bytes:
                            raise GitOutputLimitError("Git 查询输出超过上限")
                while True:
                    try:
                        status = process.wait(timeout=wait_interval())
                    except subprocess.TimeoutExpired:
                        continue
                    if status != 0:
                        raise failure or GitError("Git 查询失败")
                    return bytes(data)
            except OSError:
                raise GitError("无法读取 Git 查询结果") from None
            finally:
                if process.poll() is None:
                    process.kill()
