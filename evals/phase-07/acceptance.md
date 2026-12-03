# Phase 07 v0.7 评测记录

## 基准与复跑

`synthetic-v1` 的四个原创样本和 `reviewed-v1` 标签随 wheel 安装。每个样本记录来源、语言、故障类别、新旧快照 SHA 和人工证据。无缺陷样本显式声明空参考列表。校验重建真实 Git 提交并确认参考行位于对应侧的变更中。

```sh
uv run --locked reviewguard-eval validate
uv run --locked reviewguard-eval run --output /tmp/phase07-offline.json
uv run --locked reviewguard-eval gate evals/phase-07/offline-baseline.json /tmp/phase07-offline.json
uv run --locked --env-file .env reviewguard-eval run --live --model qwen3.8-flash --repetitions 2 --output /tmp/phase07-live.json
```

_回归基线_见 [offline-baseline.json](offline-baseline.json)。对照核对固定样本、快照、标签、运行来源、模型、提示摘要、预算、价格参数与重复次数。产物另记实现摘要，用于追溯两个版本。匹配使用 `path + side + start/end + severity` 一对一计数。同锚点重复发现计作额外误报，Verifier 否决的候选单独保留。位置和严重度是自动评分代理，语义是否相同仍需人工复核。

查准率为 TP / (TP + FP)，召回率为 TP / (TP + FN)。定位准确率根据参考位置核算，不要求严重度一致，并将验证报告中保留的未定位候选计入分母。基础和探索模式只记录能定位的发现及丢弃位置的运行原因。证据覆盖按保留发现中有验证引用的比例计算。工具成功率根据实际调度结果计算。失败和取消仍保留参考标签，部分完成单独计数。P95 用最邻近秩法，时延包含每次审查的端到端耗时，按增删行数分档。零分母输出 `null`。Token 合计仅统计已知用量，缺失按运行计数。价格文件记录来源和输入输出单价，未提供时成本为 `null`。

## 离线回归

| 模式 | TP / FP / FN | 证据引用覆盖 | 替身 Token | 完成 |
| --- | --- | ---: | ---: | ---: |
| Baseline | 2 / 0 / 1 | 0% | 1,892 | 4/4 |
| Agentic | 3 / 0 / 0 | 0% | 3,438 | 4/4 |
| Verified | 3 / 0 / 0 | 100% | 4,857 | 4/4 |
| Optimized | 3 / 0 / 0 | 100% | 4,625 | 4/4 |

离线 Token 是替身的 UTF-8 字节近似。Verified 的验证请求把中文转成 Unicode 转义，并在每条证据中重复传输应用已校验的仓库和快照身份。Optimized 保留引用 ID、代码、行号和完整报告证据，采用 UTF-8 并省略两项元数据。替身用量减少 4.8%。对同一请求的验收还逐项比较候选和可引用证据，确认实际消息字节减少。关闭 `compact_verification_context` 即使用原请求格式。

CI 固定离线质量、终态、每例诊断、工具结果和替身用量。故障注入确认一个样本收到 503 后其余样本完成。回归样例确认同锚点重复、base 侧范围漂移、用量缺失和配置不兼容可识别。手动用降级产物运行 `gate` 返回 1，冻结基线复跑返回 0。墙钟时延仅用于观测。

## 真实模型与交付边界

2026-12-03 在百炼用 `qwen3.8-flash` 对相同四个合成样本执行两轮，共三十二次审查。每次截止时间 30 秒，输入上限 32 KiB，输出上限 2,048 Token。全部样本属于 1–20 行变更档。保留逐次运行 ID、快照、错例位置、用量和终态。[脱敏实测产物](live-qwen3.8-flash.json)

| 模式 | TP / FP / FN | 查准率 | 召回率 | 行号准确率 | P95 | 已知 Token | 完成 / 部分完成 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 2 / 4 / 4 | 33.3% | 33.3% | 100% | 16.65 秒 | 8,875 | 8 / 0 |
| Agentic | 1 / 3 / 5 | 25.0% | 16.7% | 100% | 25.81 秒 | 48,457 | 6 / 2 |
| Verified | 2 / 4 / 4 | 33.3% | 33.3% | 66.7% | 30.02 秒 | 68,213 | 5 / 3 |
| Optimized | 1 / 5 / 5 | 16.7% | 16.7% | 66.7% | 16.68 秒 | 68,718 | 7 / 1 |

Verified 和 Optimized 的证据引用覆盖率均为 66.7%，工具调用成功率分别为 97.1% 和 100%。本轮 Optimized 的 P95 降低约 44%，已知 Token 增加约 0.7%，严格匹配召回下降。部分完成的用量可能只覆盖模型已回传的请求。低样本量、重复结果波动和较少的可定位发现限制结论。紧凑模式保持显式启用。V1.0 的查准率、召回率和定位目标在该组数据上尚未达到。

### 错误归因

- `empty-guard` 的参考为 `average.py` base 第 2 行 P2。Verified 两轮均定位到 base 第 2–3 行。Optimized 第二轮同时偏移到 P1。回归测试保留原标签，验证扩大范围会分别计入一次误报和一次漏报。
- `label-contract` 的参考为 `labels.py` head 第 1 行 P2。Agentic 两轮定位正确但报 P1，Baseline 两轮分别报 P2 和 P3。Verified 一轮工具结果受限，另一轮验证未完成。真实运行保留完成度和严重度差异。
- `localized-status` 的参考为 `display.py` head 第 2 行 P2。Optimized 第一轮报 P1 且验证未完成，第二轮位置与级别均匹配。Verified 第二轮接近 30 秒截止，报告为部分完成。
- `rename-local` 在八次真实运行中均未产生发现。离线失败注入确认故障样本依然计入召回分母。

### 验收

- 从锁文件安装，Ruff 检查与格式检查通过。全量本地测试和独立安装 wheel 的全量测试各为 373 通过、1 跳过。另用 Semgrep 1.145.0 启用可选 Phase 05 用例，4 项通过。
- wheel 中的 `reviewguard-eval validate`、`run` 和 `gate` 通过。真实百炼评测使用配置的模型别名，供应商可能在后续运行调整该别名所指版本。
- Langfuse 使用 [OTLP/HTTP](https://langfuse.com/docs/observability/get-started#opentelemetry-api)。HTTP 替身验证运行 ID 对应、只允许结构化运行元数据、部分拒收时继续保存本地结果。本次环境缺少 Langfuse 凭据，实际项目中的轨迹可见性待验证。费用缺少对应价格快照，保留为未知。
