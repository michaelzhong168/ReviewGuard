"""读取作为审查输入的本地文本。"""

from pathlib import Path


def read_text_input(path: Path) -> str:
    """读取 UTF-8 文件，保留原始空白字符和换行符。

    异常：
        OSError：文件无法打开或读取，包括文件不存在的情况。
        UnicodeDecodeError：文件含有无效的 UTF-8 字节序列。
    """
    with path.open(encoding="utf-8", newline="") as stream:
        return stream.read()
