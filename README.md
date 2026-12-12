# ReviewGuard

ReviewGuard 在本机读取 Git 变更，通过阿里云百炼审查代码，在终端输出带文件路径、行号和复核状态的报告。默认安装可直接运行基础审查、Agent 探索、工作流与独立复核，无需启动 GitHub App、数据库服务或任务队列。

## 本地快速开始

准备 Python 3.12、uv 和 Git。在 ReviewGuard 目录运行以下命令。若已有 `.env`，请保留原配置。

```sh
uv sync --locked
cp -n .env.example .env
```

在本地 `.env` 中填写 `DASHSCOPE_API_KEY`，核对所在地域的 `LLM_BASE_URL`（以 `/compatible-mode/v1` 结尾）和 `LLM_MODEL`。Git 忽略 `.env`。**有可审查内容时，选中的差异行会发送到配置的百炼业务空间。** Agent 和工作流还可能发送关联代码。仅审查获准发送的仓库。空差异无需模型凭据。

```sh
# 在 ReviewGuard 目录直接审查其他仓库，替换为实际路径
uv run --locked --env-file .env reviewguard --repo /path/to/project --staged
uv run --locked --env-file .env reviewguard --repo /path/to/project --unstaged --format markdown

# 省略 --repo 时审查当前仓库
uv run --locked --env-file .env reviewguard --base main --head HEAD --format json
```

`--repo` 指定本地 Git 工作树目录，范围覆盖所在仓库。相对路径按命令启动目录解析，包括 `--checkpoint` 和 `--extensions`。命令不会切换工作目录或自动加载目标仓库的 `.env`。可用 `--model` 覆盖 `LLM_MODEL`。

| 模式 | 用途 |
| --- | --- |
| `basic`（默认） | 对选中的差异执行一次模型审查。 |
| `agent` | 允许模型在固定快照中查看关联代码。文本搜索需要 Ripgrep（`rg`）。 |
| `workflow` | 分步执行审查，可指定本机 SQLite 检查点以便恢复。 |
| `verified` | 在工作流中独立复核候选发现及其证据。 |

## 审查范围与报告

下文使用安装后的 `reviewguard` 命令。也可以继续在项目目录用 `uv run --locked --env-file .env reviewguard` 加相同参数。若需全局命令，运行 `uv tool install .`，并通过进程环境提供模型配置。

```sh
reviewguard --staged
reviewguard --unstaged --format markdown
reviewguard --base main --format json > review.json
reviewguard --base main --head HEAD --format json
```

每次选择一种范围。`--staged` 比较 HEAD 与暂存区。`--unstaged` 比较暂存区与已跟踪的工作区内容。仅传 `--base` 时比较共同祖先与当前 HEAD，同时指定 `--base` 和 `--head` 时直接比较两个提交。

固定提交和暂存比较分别使用目标提交和暂存区中的 `.gitattributes`。未暂存采集发现声明外部 Git 过滤器的变更时，会跳过相关内容并在部分完成的报告中说明原因。

默认用 Rich 展示结果。`--format json` 生成版本化报告，`--format markdown` 生成可读报告。报告写入 stdout，诊断写入 stderr。退出码 `0` 表示审查完成或 Diff 为空，`1` 表示部分完成或失败，`2` 表示参数无效，`130` 表示取消。报告状态区分空 Diff 与审查完成但无发现。

## 开发与检查

使用 Python 3.12、uv、Git 和 Ripgrep。在 macOS 或 Linux 上执行：

```sh
uv sync --locked
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest -q -W error
uv build
```

默认环境运行本地功能测试。服务测试另用 `uv run --locked --extra service pytest -q -W error tests/phase-08`。项目规划见本地 `docs/PROGRESS.md` 和 `docs/ROADMAP.md`，开发和审核约定见 [AGENTS.md](AGENTS.md)。

测试按路线图放在 `tests/phase-00/` 至 `tests/phase-10/`。测试文件采用 `test_unit_<阶段>_<单元>_<主题>.py`，例如 `tests/phase-01/test_unit_01_07_cli.py` 对应 Unit 01-07。可运行 `uv run --locked pytest -q -W error tests/phase-01` 单独验证 Phase 01。各阶段的专用样本随该阶段存放，共用夹具定义在 `tests/conftest.py`。

Phase 00 工程底座提供配置、Git 和百炼适配器的装配入口 `reviewguard.bootstrap.build_review_resources`。该包可以在无真实凭据的环境导入并运行离线测试。模型调用前，从本地环境提供百炼配置。代码分层和工程约定见 [AGENTS.md](AGENTS.md)。

`reviewguard.bootstrap.run_review` 是单次审查的 Python 入口。传入仓库路径、`ReviewRequest` 和百炼模型名，即可审查暂存变更或显式 base/head，取得可序列化的 `ReviewReport`。有可审查内容时，通过 `uv run --env-file .env` 提供模型配置。空 Diff 可直接返回，模型失败通过报告的阶段和原因码定位。

## 固定快照查询工具

应用可用 `reviewguard.bootstrap.build_review_tools` 将已采集的 Git 差异装配成只读工具。搜索工具运行 PATH 上的 Ripgrep（`rg`），历史查询使用 Git。

| 工具 | 调用权限 | 参数与结果 |
| --- | --- | --- |
| `search_code` | `repository:search` | `side` 为 `base` 或 `head`，`query` 为区分大小写的单行字面文本。返回路径、1 起算的行号与匹配行。 |
| `find_symbol` | `repository:search` | `side` 和 `symbol`。按区分大小写的完整标识符查找，返回匹配行。 |
| `get_git_history` | `repository:read_history` | 提交审查查询固定的 `base..head`，本地变更查询采集时的 HEAD 历史。返回提交 ID 和标题。 |

三项工具均可传仓库相对 `path`（文件或目录）和 `limit`（默认 20，上限 100）。JSON Lines 首行记录来源及 `has_more`，后续逐条返回结果。每次调用上限为 5 秒和 32 KiB 输出。达到输出字节上限时，`ToolResult.truncated` 为真，末行可能被裁剪。搜索读取固定快照的 UTF-8 文本，按路径与行号输出。输入超出 4096 个文件或 8 MiB 时返回 `output_limit`，可缩小路径范围。缺少 `rg` 时返回 `dependency_unavailable`。

## 对照基础审查与 Agent 审查

对同一对提交运行两种模式。默认 `basic` 只把选中的 Diff 行发给模型。`agent` 需要支持 Tool Calling 的百炼模型，也会发送从该 Git 快照读取的关联代码。

```sh
reviewguard --base HEAD^ --head HEAD --mode basic --model qwen3.8-flash --format json
reviewguard --base HEAD^ --head HEAD --mode agent --model qwen3.8-flash --format json
```

Agent 可查询差异、文件清单、文本行和搜索结果。整次运行默认 30 秒，Agent 最多运行 6 轮模型、调度 8 次工具，并累计使用最多 128 KiB 的探索上下文。提前停止的报告标为部分完成，保留已回传的工具证据及停止原因。初始 Diff 覆盖率按完整纳入提示的变更文件数计算。即使覆盖率为 100%，预算用尽也可能导致审查部分完成。

两种模式共用 `ReviewReport`。有探索结果时，JSON 的 `exploration.evidence` 记录工具返回的位置，侧别对应报告 `snapshot` 中的固定版本。该字段记录本轮读到的位置，发现仍锚定于初始 Diff 中的变更行。Python 调用方可通过 `run_review(..., mode=ReviewMode.AGENT)` 启用同一流程。

离线跨文件样例采用两次固定提交之间的标签变更。运行以下命令对照两种模式，并复验工具预算耗尽后的报告。测试使用真实 Git 和替换 HTTP 传输的真实 SDK。

```sh
uv run --locked pytest -q -W error tests/phase-02/test_unit_02_08_agent_review.py
```

## 运行与恢复 LangGraph 审查

`workflow` 用 LangGraph 分步执行同一套只读审查，输出 v1.0 报告。它沿用 Agent 模式的模型和工具额度，已完成的模型轮次及工具结果可通过 SQLite 检查点继续。

```sh
reviewguard --base HEAD^ --head HEAD --mode workflow --format json
reviewguard --staged --mode workflow --checkpoint "$HOME/reviewguard.sqlite" --format json
reviewguard --checkpoint "$HOME/reviewguard.sqlite" --resume <运行ID> --format json
```

使用 `--checkpoint` 时，运行 ID 写入 stderr。恢复时指定原数据库和 ID，并使用原审查目录（例如再次传入相同的 `--repo`），沿用原模型、Git 范围和截止时间。默认截止时间为 30 秒，停顿时间计入该时限。固定提交按原 SHA 重新读取。暂存区和工作区的原始内容无法复验时，需新建一次审查。

若中断时模型请求的结果未知，恢复会报告 `model_outcome_unknown`，该请求可能已经计费。已保存的模型结果会继续用于下一节点，已完成的运行可直接读回原报告。模型服务明确返回 HTTP 429 时，每轮最多额外尝试一次，每次尝试都计入六次模型调用的总限额。

数据库可能包含提示正文和代码片段，使用个人目录中的受信文件。数据库和同目录下的 `.lock` 文件权限为当前用户可读写。一个数据库同时用于一次运行。需要清理时，先结束使用该数据库的进程，再移除数据库及其锁文件。

以下离线回归使用真实 Git、LangGraph 和 SQLite，并用替代 HTTP 传输验证百炼 SDK 的接入。恢复用例会在新进程中读取前一进程的检查点。

```sh
uv run --locked pytest -q -W error tests/phase-03
```

## 独立验证候选

`verified` 在 LangGraph 审查定位后，按严重度依次核查候选。每个候选包含触发条件和影响。验证节点读取同一 Git 快照的候选行，核对侧别、版本、行号和原文，再向百炼发送新请求。Verifier 只接收当前候选和核对过的证据，使用同一模型。JSON 的 `verification.results` 保存原候选、证据、判定和原因，Markdown 展示判定与证据位置。

```sh
reviewguard --base HEAD^ --head HEAD --mode verified --format json
reviewguard --staged --mode verified --checkpoint "$HOME/reviewguard.sqlite" --format markdown
reviewguard --checkpoint "$HOME/reviewguard.sqlite" --resume <运行ID> --format json
```

Reviewer 与 Verifier 共用默认 30 秒、6 次模型调用、8 次工具调用和 128 KiB 上下文额度。验证最多预留 4 个候选，Python 调用方可通过 `run_workflow_review(..., verify_findings=True, max_verification_candidates=...)` 指定上限。失败或跳过使审查标为部分完成，已完成的判定继续保留。已保存的验证结果在恢复时复用，结果未知的模型调用记录为失败。结构化报告包含快照证据原文，按仓库代码处理。

`build_comment_preview(report, enabled=True)` 可生成已证实且具有固定提交行号的 GitHub 评论预览。预览沿用报告内的候选 ID。离线验收使用真实 Git、SQLite、LangGraph 和替换网络传输的 SDK。

```sh
uv run --locked pytest -q -W error tests/phase-04
```

## 高级上下文

在独立验证模式中启用 `--advanced-context`，按固定 Git 版本筛选文本，通过 Python Tree-sitter 补充变更窗口、定义、直接导入的定义及关联测试。以相同 base/head 和模型省略该选项即可对照。额外发送给百炼的内容来自被选中的快照，`--format json` 的 `context` 字段记录文件对象、补充片段、裁剪、静态规则、阶段字节用量和估算 Token。供应商返回的实际 Token 继续通过 `usage` 和 `verification.usage` 提供。

```sh
reviewguard --base HEAD^ --head HEAD --mode verified --advanced-context --format json
```

常见凭据路径、私钥、生成文件、二进制、非 UTF-8 文本及超过 64 KiB 的文件会从高级上下文中排除。该模式的工具限于筛选后的固定 Diff、文件清单和文件读取。派生正文缓存仅存在于当前进程，最多保留 64 条及 5 分钟。恢复时沿用检查点的模式，并复验原快照及提示。

若要启用静态规则，在 PATH 提供 Semgrep 1.145.0。可通过 `uv tool install --python 3.12 --with pydantic==2.12.5 semgrep==1.145.0` 安装。该规则仅在临时目录内扫描纳入的 Python 快照文本。扫描缺失、超时或失败会记录在报告中，仍可继续模型审查。

```sh
REVIEWGUARD_TEST_SEMGREP=1 uv run --locked pytest -q -W error tests/phase-05
```

## Phase 06 · 可选审查扩展

将 [扩展清单样例](examples/review-extensions.toml) 复制到待审查仓库之外。管理员审核清单，填写仓库绝对根路径，再按需开启 `enable_skills`、`enable_rag`、`enable_mcp`。

```bash
reviewguard --staged --mode verified --extensions /path/to/review-extensions.toml --format json
```

- **Skills** 按变更路径 glob 和规则匹配，按名称排序。应用将已批准的指导发给 Reviewer。
- **RAG** 从当前清单的已批准正文重建 SQLite FTS5 索引。检索结果带来源、版本、正文摘要和行范围。修改或删除清单文档在下一次运行生效。
- **MCP** 支持在明确批准的本机 HTTP 端点获取参考资料。适配器使用 MCP 2025-06-18 Streamable HTTP，读取工具列表的首页，且只执行允许清单内显式声明只读的无参数文本工具。服务从应用接收固定空参数。读取、重发现、输出和会话关闭受截止时间约束。启用前请审核该服务及工具实现。 [MCP 传输规范](https://modelcontextprotocol.io/specification/2025-06-18/basic/transports)

启用扩展的运行使用内存工作流，可与 `--advanced-context` 一起打开。外部内容使用现有模型配置发送给 Reviewer，Verifier 使用固定 Git 证据。JSON 报告的 `context` 记录外部引用、纳入字节、裁剪、调用结果与降级诊断。默认仅运行原有审查路径。

```bash
uv run --locked pytest -q -W error tests/phase-06
```

## Phase 07 · 评测与回归

安装后运行以下入口。内置基准使用四个合成 Python 变更，覆盖删除防护、跨文件契约、中文状态和已审阅的无缺陷变更。

```sh
uv run --locked reviewguard-eval validate
uv run --locked reviewguard-eval run --output /tmp/reviewguard-eval.json
uv run --locked reviewguard-eval gate evals/phase-07/offline-baseline.json /tmp/reviewguard-eval.json
uv run --locked reviewguard-eval summary /tmp/reviewguard-eval.json
```

四组使用相同的 Git 提交、标签、模型和公开输入预算。Baseline 用基础审查，Agentic 增加只读探索，Verified 增加独立验证，Optimized 在 Verified 上缩小验证请求。紧凑请求将中文直接编码为 UTF-8，只发送证据 ID、位置和正文。完整快照身份与引用校验仍由应用保存。Python 调用方可用 `run_workflow_review(..., verify_findings=True, compact_verification_context=True)` 开启。

默认离线运行使用真实 Git、OpenAI SDK 和 LangGraph，并在 HTTP 边界重放固定响应。交付基线和 CI 使用此模式。真实百炼评测从已配置的业务空间运行，可重复多次观察波动。

```sh
uv run --locked --env-file .env reviewguard-eval run --live --repetitions 2 --output /tmp/reviewguard-live.json
```

真实用量由模型服务返回。可选的 `--pricing` 接收 JSON，字段为 `source`、`currency`、`input_per_million` 和 `output_per_million`。只有已知用量进入估算。配置 `LANGFUSE_BASE_URL`、`LANGFUSE_PUBLIC_KEY` 和 `LANGFUSE_SECRET_KEY` 后，可显式附加 `--langfuse`，上传带运行 ID 的模型、工具与图节点元数据。服务拒绝或暂时不可用时，保留本地结果及观测状态。[Langfuse OTLP 接入说明](https://langfuse.com/docs/observability/get-started#opentelemetry-api)

指标口径、错误分析和验收证据见 [Phase 07 评测报告](evals/phase-07/acceptance.md)。

## 可选安装 · GitHub App 和任务服务（Phase 08）

服务依赖随 `reviewguard[service]` 安装。使用 uv 时按下方示例显式传入 `--extra service`。服务需要 PostgreSQL 16+、Redis 7+ 和 GitHub App。授予 App **Contents: Read** 和 **Pull requests: Read**，订阅 **Pull request** 事件并安装到选定仓库。启用发布的安装需要 **Pull requests: Write**。Webhook 指向服务的 HTTPS 地址 `/v1/github/webhook`，选择 JSON 格式并设置独立的 Webhook 密钥。

在运行环境或被忽略的 `.env` 配置 `.env.example` 中的服务字段和百炼配置。数据库 URL 使用 PostgreSQL DSN，broker URL 使用 Redis DSN。将 App 私钥和仓库授权文件保存在服务用户私有目录。授权文件是 JSON 数组，每项包含 `installation_id`、`repository_id`、`api_token` 和可选的 `publish`（默认 `false`）。每个仓库使用独立的至少 32 字符随机字母数字凭据。修改授权配置后重启 API 和工作器。安装权限在接收、读取、执行和发布时重新核验。

```json
[
  {"installation_id": 123, "repository_id": 456, "api_token": "<填入随机凭据>", "publish": false}
]
```

```sh
uv sync --locked --extra service
uv run --locked --extra service --env-file .env reviewguard-service migrate
# 分别运行以下三个进程
uv run --locked --extra service --env-file .env reviewguard-service serve
uv run --locked --extra service --env-file .env reviewguard-service dispatch
uv run --locked --extra service --env-file .env reviewguard-service worker
```

`/docs` 提供 OpenAPI 说明。API 使用 `Authorization: Bearer …`。向 `POST /v1/tasks` 提交安装 ID、仓库 ID 和 PR 编号，接收任务 ID；再通过 `GET /v1/tasks/{id}` 查询状态，`GET /v1/tasks/{id}/report` 获取报告和预览，`POST /v1/tasks/{id}/cancel` 取消待处理任务。重复提交同一安装、仓库、版本和审查策略返回已有任务。任务遇到旧版本标为 `stale`，已保存的报告可追溯。报告和检查点按仓库代码管理，Redis 消息只携带任务 ID。

发布使用显式的 PR head 和一条 GitHub Review。写入前重新校验 base、head 和写权限。只有独立验证确认且 GitHub 补丁仍可定位的发现进入行内评论，其余纳入报告。GitHub 在校验后仍可收到新提交，GitHub Review 继续锚定旧提交，任务查询会显示 `stale`。响应丢失或工作器在写入前后终止时，任务保留 `unknown`，后台按任务标识、App 身份和提交对账。若 GitHub 始终查不到对应 Review，任务保留该状态供运营核查。

```sh
uv run --locked --extra service pytest -q -W error tests/phase-08
```

将 `REVIEWGUARD_TEST_POSTGRES` 和 `REVIEWGUARD_TEST_REDIS` 分别指向专用测试数据库和 Redis 实例可启用真实依赖验收。GitHub 实测应使用授权测试仓库，先在预览模式核对报告中的 head 和侧别，再在该仓库开启发布，推送一个新提交并核对 GitHub Review。重投同一事件核对任务及 Review 数量。撤销授权、取消任务和推送更晚提交分别核对安全停止与过期状态。
