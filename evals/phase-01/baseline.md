# Phase 01 v0.1 基础审查基线

[样本清单](../../tests/phase-01/fixtures/cases.json) 冻结了八个原创 Python 变更和对应的 Git SHA-1。样本覆盖四个缺陷、三个无缺陷变更和一个证据不足变更。缺陷和证据不足标签带有仓库相对路径、Diff 侧别、一基行号和该行的原文。跨文件样本另外记录未改动的被调用函数位置。样本来自本项目为评测创作的最小仓库，可随仓库分发。

| 样本 | 人工预期 | 位置 |
| --- | --- | --- |
| `retry-boundary` | 达到重试上限时多允许一次重试 | head `retry.py:2` |
| `shared-cache` | 使用默认参数的调用共享可变字典 | head `cache.py:1` |
| `removed-empty-default` | 删除空输入的默认返回后，求均值抛出除零异常 | base `stats.py:3` |
| `timeout-unit` | 秒数被毫秒接口直接使用 | head `queueing.py:4`，相关证据在 `worker.py:1` |
| `external-order` | 调用方对象的默认排序未知 | head `display.py:2` |
| `safe-rename` | 仅重命名局部变量，无预期发现 | |
| `clamp-negative` | 按需求把负容量归零，无预期发现 | |
| `public-docstring` | 补充文档，无预期发现 | |

对照时先匹配仓库相对路径、Diff 侧别和包含标注行的行范围，再复核候选描述是否指向同一行为。每份报告可用一次匹配命中同一标签。证据不足的样本留待人工复核。当前基线未计算准确率或召回率。

## 离线端到端

[模型夹具](../../tests/phase-01/fixtures/scenarios.json) 固定合成模型标识 `phase-01-fixture-model`。测试从 Typer 命令进入，使用 2.5 秒的模型超时、版本 `1.0` 的审查提示、OpenAI Python SDK 和 HTTP 传输替身。合成成功响应提供固定用量 64 输入、18 输出、82 总 Token。真实 Git 验证提交、Diff 和标注行，JSON 报告由测试直接解析。

| 场景 | 命令结果 | 报告 |
| --- | --- | --- |
| 新侧发现和旧侧删除行发现 | 退出 0 | `completed`，一条待复核发现，位置与固定提交的标注一致 |
| 有 Diff、无发现 | 退出 0 | `completed`，发现列表为空 |
| 相同提交 | 退出 0，无模型请求 | `empty_diff` |
| 读超时 | 退出 1 | `failed` / `model_timeout` |
| 无效 HTTP 响应正文 | 退出 1 | `failed` / `model_response_invalid` |
| 模型生成非 JSON | 退出 1 | `failed` / `invalid_json`，保留响应中的用量 |
| 模型返回不存在的第 99 行 | 退出 1 | `partial` / `finding_location_invalid`，发现列表为空 |

01-07 初版 `06537a5` 曾将第 99 行写入 `completed` 报告。修订 `9cfa0e3` 接入 01-06 的定位核对后，该场景返回部分完成，stderr 包含原因码。复跑命令见 [评测入口](../README.md)。

## 真实百炼 CLI 冒烟

2026-12-01 从 `9cfa0e3` 构建非可编辑 wheel。安装后发送 `retry-boundary` 的固定提交 Diff，模型为 `qwen3.7-plus`，审查提示为 `1.0`，整次运行上限为 30 秒，输入上限为 32 KiB，模型输出上限为 2048 Token。请求使用 JSON Object 模式。

```sh
reviewguard --base 'HEAD^' --head HEAD --model qwen3.7-plus --format json
```

命令退出 0，stdout 可解析为版本 `1.0` 报告，状态为 `completed`，记录了样本清单中的 base/head SHA 和一条待复核发现 `retry.py:2`（head）。百炼报告 376 输入、788 输出、1164 总 Token。其他七个样本的模型质量、跨模型稳定性及严格 Schema 能力尚无真实运行记录。
