"""在隔离的临时输入目录运行固定版本的本地 Semgrep 规则。"""

import json
import os
import shutil
import signal
import ssl
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from reviewguard.schemas.context import ContextSource
from reviewguard.tools.git_diff import GitFileVersion

SEMGREP_VERSION = "1.145.0"
_RULE = "reviewguard-python-mutable-default"
_RULES = """rules:
  - id: reviewguard-python-mutable-default
    message: Mutable list default persists across calls.
    severity: WARNING
    languages: [python]
    pattern: |
      def $FUNC(..., $PARAM=[], ...):
          ...
"""


def scan_python(
    files: list[tuple[GitFileVersion, bytes]], timeout_seconds: float
) -> tuple[tuple[ContextSource, ...], str]:
    """返回行范围和扫描状态，只向进程提供选中的快照正文。"""
    executable = shutil.which("semgrep")
    if not files:
        return (), "semgrep_no_targets"
    if executable is None:
        return (), "semgrep_unavailable"
    deadline = monotonic() + timeout_seconds
    with TemporaryDirectory(prefix="reviewguard-semgrep-") as folder:
        root = Path(folder)
        env = {
            "PATH": os.defpath,
            "HOME": folder,
            "XDG_CONFIG_HOME": folder,
            "SEMGREP_SEND_METRICS": "off",
            "SEMGREP_ENABLE_VERSION_CHECK": "0",
        }

        if bundle := ssl.get_default_verify_paths().cafile:
            env["SSL_CERT_FILE"] = bundle

        def run(*args: str) -> bytes:
            with (root / "output.json").open("w+b") as output:
                with subprocess.Popen(
                    (executable, *args),
                    cwd=root,
                    env=env,
                    stdout=output,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                ) as process:
                    try:
                        status = process.wait(
                            timeout=max(0.001, deadline - monotonic())
                        )
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        raise
                    if status or output.tell() > 2 * 1024 * 1024:
                        raise ValueError(
                            "Semgrep command failed or exceeded its output limit"
                        )
                output.seek(0)
                return output.read()

        try:
            if run("--version").decode().strip() != SEMGREP_VERSION:
                return (), "semgrep_version_mismatch"
            (root / "rules.yml").write_text(_RULES, encoding="utf-8")
            targets = {}
            for index, (file, data) in enumerate(files):
                name = f"target_{index}.py"
                (root / name).write_bytes(data)
                targets[name] = (
                    file,
                    data.count(b"\n") + bool(data and not data.endswith(b"\n")),
                )
            result = json.loads(
                run(
                    "scan",
                    "--config",
                    "rules.yml",
                    "--metrics=off",
                    "--disable-version-check",
                    "--json",
                    "--jobs=1",
                    "--no-git-ignore",
                    "--max-target-bytes=65536",
                    *targets,
                )
            )
            matches = []
            for match in result["results"]:
                file, line_count = targets[match["path"]]
                first, last = match["start"]["line"], match["end"]["line"]
                if (
                    type(first) is not int
                    or type(last) is not int
                    or not 1 <= first <= last <= line_count
                ):
                    return (), "semgrep_invalid_location"
                matches.append(
                    ContextSource(
                        side="head",
                        path=file.path,
                        object_id=file.object_id,
                        start_line=first,
                        end_line=last,
                        reasons=(_RULE,),
                    )
                )
            return tuple(
                sorted(
                    matches,
                    key=lambda item: (item.path, item.start_line, item.end_line),
                )
            ), ("semgrep_partial" if result["errors"] else "semgrep_completed")
        except subprocess.TimeoutExpired:
            return (), "semgrep_timeout"
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
        ):
            return (), "semgrep_failed"
