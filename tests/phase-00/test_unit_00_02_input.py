"""验证文件输入的文本保真和异常传播。"""

from pathlib import Path

import pytest

from reviewguard.tools.filesystem import read_text_input


def test_read_text_input_preserves_unicode_and_line_endings(tmp_path: Path) -> None:
    # 用中文和混合换行符验证输入按原样读取，避免审查前改变文本。
    path = tmp_path / "review.diff"
    text = " 审查输入\r\n+变更\n 上下文\r"
    path.write_bytes(text.encode("utf-8"))

    assert read_text_input(path) == text


def test_read_text_input_accepts_empty_file(tmp_path: Path) -> None:
    # 零字节文件也是合法输入，应返回空字符串。
    path = tmp_path / "empty.diff"
    path.touch()

    assert read_text_input(path) == ""


def test_read_text_input_propagates_missing_file(tmp_path: Path) -> None:
    # 文件不存在时向调用者保留原始异常，便于区分空文件。
    with pytest.raises(FileNotFoundError):
        read_text_input(tmp_path / "missing.diff")


def test_read_text_input_propagates_invalid_utf8(tmp_path: Path) -> None:
    # 非法 UTF-8 应明确报错，避免悄悄替换待审查内容。
    path = tmp_path / "invalid.diff"
    path.write_bytes(b"\xff")

    with pytest.raises(UnicodeDecodeError):
        read_text_input(path)
