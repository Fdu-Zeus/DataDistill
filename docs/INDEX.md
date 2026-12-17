# 实验材料索引与字段说明

[项目首页](../README.md) · [实验原交付索引](../ARCHIVE.md) · [复现指南](REPRODUCE.md) · [工程架构](ARCHITECTURE.md)

## 从一行结果追到源记录

[测试表](../results/test.csv) 和 [开发表](../results/dev.csv) 分别有 85 和 38 行，每行是一道任务。按 `task_id` 关联题目，按 `cluster` 识别同源或共享输入的任务簇。

| 字段 | 含义 |
|---|---|
| `R1_B0` 至 `R1_A2` | 第一轮的四组结果 |
| `R2_B0` 至 `R2_A2`、`R2_T0` | 第二轮的四组学生及独立教师 |
| 成绩单元格 | 1 为判分成功，0 为有效但未成功，ENV 为环境故障 |
| `r1_four`、`r2_four` | 该轮四组全都有效时取 1 |
| `r2_five` | 第二轮五组全都有效时取 1 |
| `both_rounds` | 两轮八个学生结果全都有效时取 1 |

例如，筛选 `r2_four=1` 后，统计 `R2_A2=1` 且 `R2_B1=0` 得到 12 道改善题。反向筛选得到 5 道退化题。差值为 7/84。跨轮比较只选择 `both_rounds=1` 的 79 道测试题。对这些题，A2 由 31 题增至 36 题，B1 由 31 题减至 30 题。

- [两轮学生逐题表](../r2/r2_20261216T031400Z/eval_details.jsonl) 含 984 条数据。[五组逐题表](../r2/r2_20261216T031400Z/t0/analysis/details.jsonl) 含 615 条数据。这两张表共享 R2 的 492 个学生评测位置，合并时按 `round, split, group, task_id` 去重。两轮合计 1,107 个独立位置。
- 字段 `success` 表示判分成功，`env_failure` 表示基础设施故障，`fault` 为归类。显式调用提交工具记为 `submitted`，包括文本回答的作答记为 `answered`。成功率按判分器计算。
- `turn_limit`、`token_limit` 按实际终止原因计。执行错误率以实际 Python 调用为分母，恢复率以出现执行错误的轨迹为分母，要求后续成功执行并最终答对。
- [逐轮证据](../r2/r2_20261216T031400Z/t0/analysis/turns.jsonl)和[失败案例](../r2/r2_20261216T031400Z/t0/analysis/cases.json)用于追踪重复行为、报错恢复与停止原因。这里只保存统计和去标识化证据。
- [五组配对 ID](../r2/r2_20261216T031400Z/t0/analysis/paired.json) · [五组统计 JSON](../r2/r2_20261216T031400Z/t0/analysis/results.json) · [两轮配对 ID](../r2/r2_20261216T031400Z/paired.json) · [跨轮统计 JSON](../r2/r2_20261216T031400Z/results.json)

## 训练证据

| 材料 | 读取方式 |
|---|---|
| [候选顺序](../r2/r2_20261216T031400Z/manifests/candidates.json) · [数据审计](../r2/r2_20261216T031400Z/manifests/r2_data_audit.json) | 冻结列表共 1,305 项。实际使用前 720 项，前 64 项来自 R1。另有[诊断清单](../r2/r2_20261216T031400Z/manifests/diagnostic.json)，本轮未执行。 |
| [逐候选](../r2/r2_20261216T031400Z/analysis/train_tasks.csv) | 3 组 × 720 行。按组和候选索引匹配 `eligible`、`exclusion`、`policy_step`、`loss_tokens`。 |
| [逐步](../r2/r2_20261216T031400Z/analysis/train_steps.csv) | 958 行。用 `group, optimizer_step` 找到一批，通过 `ids` 关联候选。损失按 `loss_tokens` 加权，`grad_norm` 为梯度范数。 |
| [R1 原始步日志](../runs/p3/p3_1797356122/) · [R2 步记录](../r2/r2_20261216T031400Z/train/) | R1 共 81 次更新，三组各一个 JSONL。R2 共 877 次更新，每步单独一个 JSON。文件名沿用各组累计步数。 |
| [分组汇总](../r2/r2_20261216T031400Z/analysis/train_summary.csv) · [区间统计](../r2/r2_20261216T031400Z/analysis/train_windows.csv) · [训练同题](../r2/r2_20261216T031400Z/analysis/train_paired.csv) | 区分历史前缀、新增训练和累计值。B1 只纳入合格示范。A1、A2 在自己的在线状态上学习。 |
| [分轮监督量](../r2/r2_20261216T031400Z/analysis/round_tokens.csv) | 首轮和后续监督位置的 token 数。每批仅保存一个汇总损失，无法从中还原逐轮 KL。 |

## 实验时间线

| 阶段 | 方案、代码和证据 |
|---|---|
| P0 环境与算法预审 | [核查](../reports/P0_AUDIT.md) · [探针记录](../runs/p0/) · [依赖与版本](../manifests/) |
| P1 数据冻结 | [环境协议](../reports/P1_DATA_ENV.md) · [来源与文件隔离](../manifests/data_leakage_audit.md) · [重建](../rebuild/README_DATA.md) · [沙盒测试](../runs/p1/sandbox_v2.log) |
| P2 预算与恢复测试 | [报告](../reports/P2_SMOKE_AND_BUDGET.md) · [冷恢复](../runs/p2/p2_1797353353/recovery.json) · [长度探针](../runs/p2/p2len_1797354312/lengths.json) |
| R1 基线 | [正式方案](../reports/FORMAL_EXPERIMENT_PLAN.md) · [结果](../reports/P3_RESULTS.md) · [失败分析](../reports/FAILURE_ANALYSIS.md) · [审计](../reports/EXPERIMENT_AUDIT.md) · [面试](../reports/INTERVIEW_TECHNICAL_NOTES.md) |
| R2 续训 | [冻结计划](../r2/r2_20261216T031400Z/plan.json) · [扩量决策](../r2/r2_20261216T031400Z/logs/decisions.jsonl) · [锁权记录](../r2/r2_20261216T031400Z/final_lock.json) · [训练审计](../r2/r2_20261216T031400Z/reports/TRAINING_AUDIT.md) |
| T0 补充评测 | [补充协议](../r2/r2_20261216T031400Z/t0/plan.json) · [变更记录](../r2/r2_20261216T031400Z/t0/changes.jsonl) · [完成凭证](../r2/r2_20261216T031400Z/t0/complete.json) |
| 结果交付 | [五组主报告](../r2/r2_20261216T031400Z/reports/FINAL_REPORT.md) · [模型位置和校验值](../r2/r2_20261216T031400Z/reports/STUDENT_REPORT.md) · [交付复核](../provenance/DELIVERY_AUDIT.json) |

归档时的 `postprocess.json` 在压缩包创建期间生成，保留了当时的运行中状态。实际完成时间应查看 [T0 完成凭证](../r2/r2_20261216T031400Z/t0/complete.json)和[收包记录](../provenance/download_ready.json)。不要依据历史 PID 或中间状态重启实验。
