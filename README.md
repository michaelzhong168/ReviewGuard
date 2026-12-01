# ReviewGuard

Agentic Code Review & Verification

ReviewGuard 旨在审查代码变更，并为每条发现提供可追溯的代码证据和验证结果，供开发者审核。

当前处于开发准备阶段。项目规划随初始化包放在本地 `docs/`。在该目录可用时，从 `docs/PROGRESS.md` 和 `docs/ROADMAP.md` 开始。开发和人工审核约定见 [AGENTS.md](AGENTS.md)。

## 配置百炼

将 `.env.example` 复制为本地 `.env`。在本地 `.env` 将百炼 API Key 写入 `DASHSCOPE_API_KEY`，并将对应地域以 `/compatible-mode/v1` 结尾的基础地址写入 `LLM_BASE_URL`。仓库中的 `.env.example` 保留空的 API Key 字段，`.env` 由 Git 忽略。

通过 `uv run --env-file .env` 启动使用模型客户端的 Python 程序。

## 开发与检查

使用 Python 3.12、uv 和 Git。在 macOS 或 Linux 上执行：

```sh
uv sync --locked
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest -q -W error
uv build
```

Phase 00 工程底座提供配置、Git 和百炼适配器的装配入口 `reviewguard.bootstrap.build_review_resources`。该包可以在无真实凭据的环境导入并运行离线测试。模型调用前，从本地环境提供百炼配置。代码分层和工程约定见 [AGENTS.md](AGENTS.md)。

`reviewguard.bootstrap.run_review` 是单次审查的 Python 入口。传入仓库路径、`ReviewRequest` 和百炼模型名，即可审查暂存变更或显式 base/head，取得可序列化的 `ReviewReport`。有可审查内容时，通过 `uv run --env-file .env` 提供模型配置。空 Diff 可直接返回，模型失败通过报告的阶段和原因码定位。
