"""从固定快照提取 Python 定义的 Git 行范围。"""

from dataclasses import dataclass

from tree_sitter import Language, Parser
from tree_sitter_python import language

_PYTHON = Language(language())


@dataclass(frozen=True)
class Symbol:
    """Python 定义的名称和闭区间。"""

    name: str
    first: int
    last: int


def python_symbols(data: bytes) -> tuple[Symbol, ...] | None:
    """解析错误时返回 None。Tree-sitter 的列坐标使用 UTF-8 字节。"""
    root = Parser(_PYTHON).parse(data).root_node
    if root.has_error:
        return None
    pending = [root]
    symbols = []
    while pending:
        node = pending.pop()
        if node.type in {"function_definition", "class_definition"}:
            name = node.child_by_field_name("name")
            if name is not None and name.text is not None:
                last = node.end_point.row + bool(node.end_point.column)
                symbols.append(
                    Symbol(name.text.decode(), node.start_point.row + 1, last)
                )
        pending.extend(reversed(node.named_children))
    return tuple(symbols)
