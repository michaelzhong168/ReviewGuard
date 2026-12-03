"""通过真实 Git 仓库验收固定差异、快照复用与新旧行映射。"""

import json
from collections.abc import Callable
from pathlib import Path
from subprocess import CalledProcessError

import pytest

from reviewguard.schemas.review import CommitSnapshot
from reviewguard.tools.git import (
    GitIndexError,
    GitOutputLimitError,
    GitReferenceError,
    GitRepository,
    GitSnapshotChangedError,
)
from reviewguard.tools.git_diff import (
    DiffOperation,
    DiffSkipReason,
    FileDiff,
    LocalSnapshot,
)


def test_staged_and_unstaged_use_independent_snapshots(
    repository_path: Path, git_command: Callable[..., bytes]
) -> None:
    # 为提交、暂存区和工作区写入不同内容，核对两种差异的边界及行号。
    example = json.loads(
        (Path(__file__).parent / "fixtures/git-diff-snapshot.json").read_bytes()
    )
    sample = repository_path / "sample.txt"
    sample.write_bytes(example["staged"]["base_text"].encode())
    git_command("commit", "-qam", "seed")
    sample.write_bytes(example["staged"]["head_text"].encode())
    git_command("add", "sample.txt")
    sample.write_bytes(example["unstaged"]["head_text"].encode())
    (repository_path / "untracked").write_bytes(b"excluded")
    repository = GitRepository(repository_path)
    index_path = repository_path / ".git/index"
    before_index = index_path.read_bytes()
    before_stat = index_path.stat().st_mtime_ns
    before_head = repository.commit()
    before_objects = sorted((repository_path / ".git/objects").rglob("*"))

    staged = repository.capture_staged()
    unstaged = repository.capture_unstaged()

    assert isinstance(staged.base, CommitSnapshot)
    assert staged.base.commit_id == before_head
    assert staged.head == unstaged.base
    assert isinstance(unstaged.head, LocalSnapshot)
    assert unstaged.head.files[0].path == "sample.txt"
    assert len(unstaged.head.files) == 1
    for capture, source in ((staged, "staged"), (unstaged, "unstaged")):
        assert len(capture.files) == 1
        (hunk,) = capture.files[0].hunks
        assert [
            [line.base_line, line.head_line, line.content.decode(), line.has_newline]
            for line in hunk.lines
        ] == example[source]["lines"]

    assert index_path.read_bytes() == before_index
    assert index_path.stat().st_mtime_ns == before_stat
    assert repository.commit() == before_head
    assert sorted((repository_path / ".git/objects").rglob("*")) == before_objects
    assert sample.read_bytes() == example["unstaged"]["head_text"].encode()
    assert (repository_path / "untracked").read_bytes() == b"excluded"
    assert repository.capture_unstaged() == unstaged
    sample.write_bytes(b"edited after capture")
    assert unstaged.head.worktree_blobs[unstaged.head.files[0].object_id] == (
        example["unstaged"]["head_text"].encode()
    )


def test_operations_and_git_paths(
    repository_path: Path, git_command: Callable[..., bytes]
) -> None:
    # 在一次提交中混合新增、删除、改名和特殊文件，覆盖侧别与跳过原因。
    original = "原始 名.txt"
    renamed = "改名\t新\n名.txt"
    (repository_path / original).write_bytes(b"file to rename\n" * 5)
    (repository_path / "deleted.txt").write_bytes(b"removed\n")
    git_command("add", ".")
    git_command("commit", "-qm", "seed")
    git_command("mv", original, renamed)
    git_command("rm", "deleted.txt")
    (repository_path / "added.txt").write_bytes(b"added")
    (repository_path / "binary.dat").write_bytes(b"\x00\x11")
    (repository_path / "empty.txt").touch()
    (repository_path / "sample.txt").unlink()
    (repository_path / "sample.txt").symlink_to("added.txt")
    (repository_path / "link").symlink_to("added.txt")
    git_command("add", ".")
    git_command("commit", "-qm", "changes")

    diff = GitRepository(repository_path).capture_commits("HEAD^", "HEAD")
    files = {(file.head or file.base).path: file for file in diff.files}
    assert len(files) == 7

    added = files["added.txt"]
    assert added.operation is DiffOperation.ADDED
    assert added.base is None
    (line,) = added.hunks[0].lines
    assert (line.base_line, line.head_line, line.has_newline) == (None, 1, False)

    deleted = files["deleted.txt"]
    assert deleted.operation is DiffOperation.DELETED
    assert deleted.head is None
    (line,) = deleted.hunks[0].lines
    assert (line.base_line, line.head_line) == (1, None)

    rename = files[renamed]
    assert rename.operation is DiffOperation.RENAMED
    assert rename.base.path == original
    assert rename.head.path == renamed
    assert rename.hunks == ()
    assert files["binary.dat"].skip_reason is DiffSkipReason.BINARY
    assert files["binary.dat"].hunks == ()
    assert files["empty.txt"].operation is DiffOperation.ADDED
    assert files["empty.txt"].hunks == ()
    assert files["empty.txt"].skip_reason is None
    assert files["sample.txt"].operation is DiffOperation.TYPE_CHANGED
    assert files["sample.txt"].skip_reason is DiffSkipReason.TYPE_CHANGE
    assert files["link"].skip_reason is DiffSkipReason.SYMLINK


def test_merge_base_excludes_changes_unique_to_base_branch(
    repository_path: Path, git_command: Callable[..., bytes]
) -> None:
    # 让基准分支和主题分支分别提交，确认分支审查从共同祖先开始。
    git_command("branch", "review-side")
    common = git_command("rev-parse", "HEAD").decode().strip()
    (repository_path / "base-only").write_bytes(b"base branch change\n")
    git_command("add", "base-only")
    git_command("commit", "-qm", "base side")
    git_command("branch", "review-base")
    git_command("switch", "--quiet", "review-side")
    (repository_path / "head-only").write_bytes(b"head branch update\n")
    git_command("add", "head-only")
    git_command("commit", "-qm", "head side")

    repository = GitRepository(repository_path)
    direct = repository.capture_commits("review-base", "review-side")
    branch = repository.capture_branch("review-base")
    assert isinstance(branch.base, CommitSnapshot)
    assert branch.base.commit_id == common
    assert branch.head == direct.head
    assert [file.operation for file in direct.files] == [
        DiffOperation.DELETED,
        DiffOperation.ADDED,
    ]
    assert [file.head.path for file in branch.files] == ["head-only"]
    with pytest.raises(GitReferenceError):
        repository.capture_branch("unknown-branch")


def test_empty_diff_is_distinct_from_skipped_files(
    repository_path: Path,
) -> None:
    # 比较真正的空差异与含跳过文件的差异，确保后者仍保留文件记录。
    repository = GitRepository(repository_path)
    assert repository.capture_staged().files == ()
    assert repository.capture_unstaged().files == ()
    assert repository.capture_commits("HEAD", "HEAD").files == ()


def test_multiple_hunks_preserve_newlines_and_line_offsets(
    repository_path: Path, git_command: Callable[..., bytes]
) -> None:
    # 在首尾制造两个差异块，核对插入导致的行号偏移和末尾换行标记。
    sample = repository_path / "sample.txt"
    original = [str(n).encode() for n in range(1, 31)]
    sample.write_bytes(b"\n".join(original))
    git_command("commit", "-qam", "numbered lines")
    updated = [b"prefix", *original[:-1], b"new last"]
    sample.write_bytes(b"\n".join(updated))
    git_command("add", "sample.txt")

    first, last = GitRepository(repository_path).capture_staged().files[0].hunks
    assert (first.base_start, first.head_start) == (1, 1)
    assert first.lines[0].base_line is None
    assert first.lines[0].head_line == 1
    assert (last.base_start, last.head_start) == (27, 28)
    removed, added = last.lines[-2:]
    assert (removed.base_line, removed.head_line, removed.has_newline) == (
        30,
        None,
        False,
    )
    assert (added.base_line, added.head_line, added.has_newline) == (None, 31, False)


def test_index_and_capture_output_limits(
    repository_path: Path, git_command: Callable[..., bytes]
) -> None:
    # 分别制造过大的文本、二进制内容和暂存区，覆盖采集预算的多个入口。
    repository = GitRepository(repository_path, max_output_bytes=512)
    sample = repository_path / "sample.txt"
    sample.write_bytes(b"x" * 1000)
    git_command("add", "sample.txt")
    with pytest.raises(GitOutputLimitError):
        repository.capture_staged()

    sample.write_bytes(b"\x00" + b"x" * 999)
    with pytest.raises(GitOutputLimitError):
        repository.capture_unstaged()

    for number in range(12):
        (repository_path / f"file-{number}").touch()
    git_command("add", ".")
    with pytest.raises(GitOutputLimitError, match="暂存区"):
        repository.capture_staged()


@pytest.mark.parametrize("change_index", [True, False])
def test_source_change_during_capture_requires_retry(
    repository_path: Path,
    git_command: Callable[..., bytes],
    monkeypatch: pytest.MonkeyPatch,
    change_index: bool,
) -> None:
    # 在采集过程中改写源数据，要求调用者重试以取得一致的快照。
    sample = repository_path / "sample.txt"
    sample.write_bytes(b"first edit\n")
    if change_index:
        git_command("add", "sample.txt")
    repository = GitRepository(repository_path)
    original = repository._diff_files

    def capture_then_edit(
        directory: Path, base: str, head: str, *, worktree: Path | None = None
    ) -> tuple[FileDiff, ...]:
        files = original(directory, base, head, worktree=worktree)
        sample.write_bytes(b"concurrent edit\n")
        if change_index:
            git_command("add", "sample.txt")
        return files

    monkeypatch.setattr(repository, "_diff_files", capture_then_edit)
    capture = repository.capture_staged if change_index else repository.capture_unstaged
    with pytest.raises(GitSnapshotChangedError):
        capture()


def test_split_index_and_intent_to_add(
    repository_path: Path, git_command: Callable[..., bytes]
) -> None:
    # 在 split index 下使用 git add -N，检查只有实际暂存的内容进入快照。
    git_command("update-index", "--split-index")
    (repository_path / "intent.txt").write_bytes(b"intent\n")
    git_command("add", "-N", "intent.txt")
    shared_indexes = {
        path: path.stat().st_mtime_ns
        for path in (repository_path / ".git").glob("sharedindex.*")
    }
    repository = GitRepository(repository_path)
    assert repository.capture_staged().files == ()
    (change,) = repository.capture_unstaged().files
    assert change.operation is DiffOperation.ADDED
    assert change.head.path == "intent.txt"
    assert {path: path.stat().st_mtime_ns for path in shared_indexes} == shared_indexes


def test_capture_does_not_run_worktree_clean_filter(
    repository_path: Path, git_command: Callable[..., bytes]
) -> None:
    # 给工作区文件配置外部 clean 过滤器，核对采集会跳过该文件。
    (repository_path / ".gitattributes").write_text("sample.txt filter=marker\n")
    git_command("config", "filter.marker.clean", "touch ran-filter && cat")
    (repository_path / "sample.txt").write_bytes(b"unstaged\n")
    result = GitRepository(repository_path).capture_unstaged()
    (change,) = result.files
    assert change.head.path == "sample.txt"
    assert change.skip_reason is DiffSkipReason.FILTER
    assert not change.hunks
    assert not result.head.worktree_blobs
    assert not (repository_path / "ran-filter").exists()


def test_unmerged_index_has_distinct_error(
    repository_path: Path, git_command: Callable[..., bytes]
) -> None:
    # 制造尚未解决的合并冲突，确认暂存区返回可识别的错误。
    git_command("branch", "review-side")
    (repository_path / "sample.txt").write_bytes(b"first branch\n")
    git_command("commit", "-qam", "first branch")
    git_command("branch", "review-base")
    git_command("switch", "--quiet", "review-side")
    (repository_path / "sample.txt").write_bytes(b"second branch\n")
    git_command("commit", "-qam", "second branch")
    with pytest.raises(CalledProcessError):
        git_command("merge", "review-base")

    repository = GitRepository(repository_path)
    with pytest.raises(GitIndexError):
        repository.capture_staged()
    with pytest.raises(GitIndexError):
        repository.capture_unstaged()


def test_gitlink_is_skipped_instead_of_mapping_commit_ids_as_lines(
    repository_path: Path, git_command: Callable[..., bytes]
) -> None:
    # 改动子模块引用，确认报告将它标为跳过，避免把提交 ID 映射为源码行。
    commit_id = git_command("rev-parse", "HEAD").decode().strip()
    git_command("update-index", "--add", "--cacheinfo", f"160000,{commit_id},nested")
    (change,) = GitRepository(repository_path).capture_staged().files
    assert change.operation is DiffOperation.ADDED
    assert change.head.path == "nested"
    assert change.head.object_id == commit_id
    assert change.skip_reason is DiffSkipReason.SUBMODULE
    assert change.hunks == ()


@pytest.mark.parametrize("has_index", [False, True])
def test_empty_index_is_an_empty_snapshot(
    repository_path: Path, git_command: Callable[..., bytes], has_index: bool
) -> None:
    # 用没有跟踪文件的暂存区做采集，确认可以得到空快照。
    index = repository_path / ".git/index"
    if has_index:
        git_command("read-tree", "--empty")
    else:
        index.unlink()
    repository = GitRepository(repository_path)
    (deleted,) = repository.capture_staged().files
    assert deleted.operation is DiffOperation.DELETED
    assert repository.capture_unstaged().files == ()
    assert index.exists() == has_index


def test_commit_attributes_are_bound_to_head(
    repository_path: Path, git_command: Callable[..., bytes]
) -> None:
    # 在提交和工作区放入不同的属性配置，核对提交审查使用目标提交中的属性。
    sample = repository_path / "sample.txt"
    sample.write_text("changed text\n")
    git_command("commit", "-qam", "updated text")
    repository = GitRepository(repository_path)
    base, head = repository.commit("HEAD^"), repository.commit()
    (repository_path / ".gitattributes").write_text("sample.txt -diff\n")

    (change,) = repository.capture_commits(base, head).files

    assert change.skip_reason is None
    assert change.hunks


def test_staged_capture_uses_staged_attributes(
    repository_path: Path, git_command: Callable[..., bytes]
) -> None:
    # 让暂存区和工作区的属性不一致，核对暂存审查采用暂存版本。
    attributes = repository_path / ".gitattributes"
    attributes.write_text("sample.txt -diff\n")
    (repository_path / "sample.txt").write_text("staged text\n")
    git_command("add", ".")
    attributes.write_text("sample.txt diff\n")

    result = GitRepository(repository_path).capture_staged()

    change = next(file for file in result.files if file.head.path == "sample.txt")
    assert change.skip_reason is DiffSkipReason.BINARY
    assert not change.hunks


def test_unstaged_capture_honors_info_attributes(
    repository_path: Path, git_command: Callable[..., bytes]
) -> None:
    # 通过仓库本地的 info/attributes 配置规则，核对工作区采集会应用该规则。
    (repository_path / ".git/info/attributes").write_text("sample.txt text eol=lf\n")
    (repository_path / "sample.txt").write_bytes(b"before\r\n")

    assert git_command("diff", "--name-only") == b""
    assert GitRepository(repository_path).capture_unstaged().files == ()
