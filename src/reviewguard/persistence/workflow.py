"""装配本地 LangGraph 检查点，管理 SQLite 文件和连接生命周期。"""

import fcntl
import os
import sqlite3
import stat
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path

import aiosqlite
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver


class WorkflowStorageError(RuntimeError):
    """检查点存储的公开错误。"""


@asynccontextmanager
async def open_workflow_checkpointer(
    path: Path | None,
    *,
    existing: bool = False,
) -> AsyncIterator[BaseCheckpointSaver]:
    """无路径时使用内存。SQLite 文件须属于当前用户且权限为私有。

    同一数据库同时只允许一次本地审查。调用者负责保留数据库及其锁文件。
    """
    serde = JsonPlusSerializer(allowed_json_modules=(), allowed_msgpack_modules=())
    if path is None:
        yield InMemorySaver(serde=serde)
        return

    if existing and not path.exists():
        raise WorkflowStorageError("找不到 SQLite 工作流检查点文件")
    # 使用独立文件持锁，避免与 SQLite 连接的锁相互干扰。
    lock_path = path.with_name(path.name + ".lock")
    with _private_file(lock_path, create=True) as lock_fd:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise WorkflowStorageError("SQLite 检查点正由另一个运行使用") from None
        except OSError:
            raise WorkflowStorageError("无法锁定 SQLite 工作流检查点") from None
        with _private_file(path, create=not existing):
            pass
        try:
            async with aiosqlite.connect(path, timeout=1) as connection:
                yield AsyncSqliteSaver(connection, serde=serde)
        except sqlite3.Error:
            raise WorkflowStorageError("无法读写 SQLite 工作流检查点") from None


@contextmanager
def _private_file(path: Path, *, create: bool) -> Iterator[int]:
    flags = os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK
    if create:
        flags |= os.O_CREAT
    try:
        fd = os.open(path, flags, 0o600)
    except FileNotFoundError:
        raise WorkflowStorageError("找不到 SQLite 工作流检查点文件或目录") from None
    except OSError:
        raise WorkflowStorageError("无法打开 SQLite 工作流检查点") from None
    try:
        info = os.fstat(fd)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.getuid()
            or info.st_mode & 0o077
            or info.st_nlink != 1
        ):
            raise WorkflowStorageError("SQLite 检查点必须是当前用户所有的私有文件")
        yield fd
    finally:
        os.close(fd)
