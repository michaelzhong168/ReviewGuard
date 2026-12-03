# 评测

[Phase 01 v0.1 基础审查基线](phase-01/baseline.md) 使用八个原创的人工标注样本。基线记录固定提交、离线场景和百炼冒烟结果，供后续模式对照复跑。

[Phase 07 v0.7 评测记录](phase-07/acceptance.md) 提供四模式对照、离线回归门槛和真实模型结果。

## 重建并验证样本

```sh
uv sync --locked
stage="$(mktemp -d)"
uv run --locked python tests/phase-01/fixtures/materialize.py retry-boundary "$stage/repository"
git -C "$stage/repository" diff HEAD^ HEAD
uv run --locked pytest -q -W error tests/phase-01/test_unit_01_08_baseline_fixtures.py
```

重建命令要求目标目录尚未创建。成功时 stdout 输出 `base`、`head` 的完整 SHA，Git 提交从固定文件和元数据重建。可用样本 ID 见 [cases.json](../tests/phase-01/fixtures/cases.json)。
