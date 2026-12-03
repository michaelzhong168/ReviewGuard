"""固定 Git 版本的内容筛选和有界本地缓存。"""

from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from threading import Lock
from time import monotonic
from typing import Literal

from reviewguard.tools.git import GitOutputLimitError, GitRepository
from reviewguard.tools.git_diff import GitDiff, GitFileVersion
from reviewguard.tools.snapshot_files import is_snapshot_path

type Side = Literal["base", "head"]
MAX_FILE_BYTES = 64 * 1024
_POLICY = "phase05-python-v1"
_TTL_SECONDS = 300
_MAX_ENTRIES = 64


@dataclass(frozen=True)
class CatalogEntry:
    """一次筛选的理由和可选正文。"""

    decision: str
    data: bytes | None = field(default=None, repr=False)


_cache: OrderedDict[tuple, tuple[float, CatalogEntry]] = OrderedDict()
_cache_lock = Lock()


def clear_context_cache() -> None:
    """清理本进程保留的固定版本正文。"""
    with _cache_lock:
        _cache.clear()


def path_exclusion(path: str) -> str | None:
    """先于任何正文读取执行路径策略。"""
    if not is_snapshot_path(path):
        return "invalid_path"
    parts = tuple(part.casefold() for part in path.split("/"))
    name = parts[-1]
    if (
        name == ".env"
        or name in {"id_rsa", "id_ed25519", ".netrc", ".npmrc", ".pypirc"}
        or {"secrets", ".aws", ".ssh"}.intersection(parts)
        or name.startswith((".env.", "credentials.", "secrets.", "service-account."))
        or PurePosixPath(name).suffix in {".pem", ".key", ".p12", ".pfx", ".jks"}
    ):
        return "sensitive_path"
    if (
        {
            "dist",
            "build",
            "vendor",
            "node_modules",
            "__pycache__",
            "generated",
        }.intersection(parts)
        or name.endswith((".min.js", ".generated.py", "_pb2.py", ".lock"))
        or name in {"package-lock.json", "yarn.lock"}
    ):
        return "generated_path"
    return None


def read_entry(
    repository: GitRepository, diff: GitDiff, side: Side, file: GitFileVersion
) -> CatalogEntry:
    """仅接受调用方从固定目录或 Diff 取得的普通文本条目。"""
    if reason := path_exclusion(file.path):
        return CatalogEntry(reason)
    if file.mode not in {"100644", "100755"}:
        return CatalogEntry("non_regular")
    snapshot = diff.base if side == "base" else diff.head
    stat = repository.root.stat()
    key = (
        repository.root,
        stat.st_dev,
        stat.st_ino,
        snapshot.commit_id if hasattr(snapshot, "commit_id") else snapshot.tree_id,
        side,
        file.path,
        file.object_id,
        _POLICY,
    )
    now = monotonic()
    with _cache_lock:
        while _cache and next(iter(_cache.values()))[0] <= now:
            _cache.popitem(last=False)
        cached = _cache.get(key)
        if cached is not None:
            return cached[1]
    try:
        data = repository.snapshot_blob(snapshot, file)
    except GitOutputLimitError:
        return CatalogEntry("file_size")
    entry = _classify(data)
    with _cache_lock:
        _cache[key] = (monotonic() + _TTL_SECONDS, entry)
        _cache.move_to_end(key)
        while len(_cache) > _MAX_ENTRIES:
            _cache.popitem(last=False)
    return entry


def _classify(data: bytes) -> CatalogEntry:
    if len(data) > MAX_FILE_BYTES:
        return CatalogEntry("file_size")
    if b"\0" in data:
        return CatalogEntry("binary")
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return CatalogEntry("invalid_encoding")
    if b"-----BEGIN " in data and b"PRIVATE KEY-----" in data:
        return CatalogEntry("private_key")
    if any(marker in data[:1024].lower() for marker in (b"@generated", b"do not edit")):
        return CatalogEntry("generated_content")
    return CatalogEntry("included", data)
