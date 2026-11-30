from pathlib import Path

import pytest

from reviewguard.tools.filesystem import read_text_input


def test_read_text_input_preserves_unicode_and_line_endings(tmp_path: Path) -> None:
    path = tmp_path / "review.diff"
    text = " 审查输入\r\n+变更\n 上下文\r"
    path.write_bytes(text.encode("utf-8"))

    assert read_text_input(path) == text


def test_read_text_input_accepts_empty_file(tmp_path: Path) -> None:
    path = tmp_path / "empty.diff"
    path.touch()

    assert read_text_input(path) == ""


def test_read_text_input_propagates_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        read_text_input(tmp_path / "missing.diff")


def test_read_text_input_propagates_invalid_utf8(tmp_path: Path) -> None:
    path = tmp_path / "invalid.diff"
    path.write_bytes(b"\xff")

    with pytest.raises(UnicodeDecodeError):
        read_text_input(path)
