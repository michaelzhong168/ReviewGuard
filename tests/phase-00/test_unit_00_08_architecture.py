"""验证已落地的领域契约和用例保持依赖方向。"""

import ast
from importlib import import_module
from pathlib import Path

import pytest


@pytest.mark.parametrize("layer", ["schemas", "review"])
def test_core_does_not_import_entrypoints_or_adapters(layer: str) -> None:
    # 静态扫描领域契约和审查用例的导入，检查绝对与相对导入的依赖方向。
    package_path = Path(import_module(f"reviewguard.{layer}").__file__).parent
    forbidden_packages = {"openai", "httpx", "celery", "fastapi", "langgraph", "typer"}
    forbidden_layers = {
        "api",
        "bootstrap",
        "cli",
        "config",
        "integrations",
        "llm",
        "models",
        "persistence",
        "tools",
        "worker",
        "workflows",
    }
    if layer == "schemas":
        forbidden_layers.add("review")
    violations = []

    for path in sorted(package_path.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level > 1:
                    modules = (
                        [f"reviewguard.{node.module}"]
                        if node.module
                        else [f"reviewguard.{alias.name}" for alias in node.names]
                    )
                elif node.module == "reviewguard":
                    modules = [f"reviewguard.{alias.name}" for alias in node.names]
                else:
                    modules = [node.module] if node.level == 0 and node.module else []
            else:
                continue

            for name in modules:
                root, _, remainder = name.partition(".")
                if root in forbidden_packages or (
                    root == "reviewguard"
                    and remainder.split(".")[0] in forbidden_layers
                ):
                    violations.append(f"{path.name}:{node.lineno}: {name}")

    assert not violations, "\n".join(violations)
