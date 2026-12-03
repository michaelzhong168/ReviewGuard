"""检索当前授权语料，引用保留精确文档及行范围。"""

import re
import sqlite3
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass

from reviewguard.config.extensions import Source

_WORD = re.compile(r"[^\W\d_][^\W_]{2,63}")


@dataclass(frozen=True)
class Passage:
    """引用中的行范围来自管理员批准的原文。"""

    document: Source
    start_line: int
    end_line: int
    text: str


def _passages(document: Source) -> Iterator[Passage]:
    lines = document.text.splitlines()
    for offset in range(0, len(lines), 8):
        chunk = lines[offset : offset + 8]
        yield Passage(document, offset + 1, offset + len(chunk), "\n".join(chunk))


def retrieve(documents: tuple[Source, ...], query: str) -> tuple[Passage, ...]:
    """重建运行级索引，文档更新和撤回随当前清单原子生效。"""
    terms = list(dict.fromkeys(_WORD.findall(query.casefold())))[:32]
    if not documents or not terms:
        return ()
    passages = [
        passage
        for document in sorted(documents, key=lambda item: item.name)
        for passage in _passages(document)
    ]
    with closing(sqlite3.connect(":memory:")) as index:
        index.execute("CREATE VIRTUAL TABLE passages USING fts5(body)")
        index.executemany(
            "INSERT INTO passages(rowid, body) VALUES (?, ?)",
            ((position, passage.text) for position, passage in enumerate(passages, 1)),
        )
        rows = index.execute(
            "SELECT rowid FROM passages WHERE passages MATCH ? ORDER BY rank, rowid LIMIT 4",
            (" OR ".join(f'"{term}"' for term in terms),),
        )
        return tuple(passages[rowid - 1] for (rowid,) in rows)
