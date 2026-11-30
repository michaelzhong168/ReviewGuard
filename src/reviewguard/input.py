"""Read local text supplied as review input."""

from pathlib import Path


def read_text_input(path: Path) -> str:
    """Read a UTF-8 file, preserving whitespace and line endings.

    Raises:
        OSError: The file could not be opened or read, including a missing file.
        UnicodeDecodeError: The file contains invalid UTF-8.
    """
    with path.open(encoding="utf-8", newline="") as stream:
        return stream.read()
