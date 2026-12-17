# 复核与复现

## 1. 离线复算结果

在有仓库读权限的电脑上克隆项目。以下命令在 Python 3.11 下验证过，无需 GPU、模型、原始题表、网络请求或第三方 Python 依赖。

```bash
git clone https://github.com/Fdu-Zeus/DataAgent-OPD.git
cd DataAgent-OPD
python -I -B tools/verify.py
```

复核脚本只读实验记录。它会校验文件、两轮的候选对齐、训练与评测 ID 交集、有效轨迹、步日志、训练损失、评测预算、模型指纹记录及各个分母。完整模式会对开发集和测试集分别复算四组、五组及跨轮配对差异。成功时最后一行为 `PASS including all paired cluster intervals`。

| 检查项 | 预期值 |
|---|---|
| 已登记的实验与依赖文件 | 1,170 份，其中 1,103 份来自第二轮正式交付清单 |
| 两轮训练步数 | B1 244、A1 359、A2 355 |
| 共同有效测试题 | 第一轮四组 80、第二轮四组 84、第二轮五组 82、两轮八组 79 |
| 共同有效开发题 | 顺序同上，36、38、38、36 |
| 第二轮五组测试成功数 | B0 22、B1 30、A1 4、A2 37、T0 63 |

`python -I -B tools/verify.py --quick` 可跳过重抽样。默认模式用 Python 的 `random.Random(42)`，先将任务 ID 排序，按首次出现的来源簇顺序建组，每次有放回抽取相同数量的簇，带入抽中簇内的全部任务，计算按题加权的差值。5,000 次抽样后取 2.5% 和 97.5% 线性插值分位数。

### 重新生成方便查看的文件

```bash
python -I -B tools/tables.py --out local/tables
python -I -B tools/figure.py --output local/overview.svg
```

生成的内容分别对应 [两份 CSV](../results/) 和[首页图](overview.svg)。图表和 CSV 是从归档数据派生的展示文件，不参与原始成绩计算。训练曲线为独立 HTML，在本机浏览器打开 [Training_720.html](../r2/r2_20261216T031400Z/analysis/Training_720.html) 即可查看损失、梯度范数、监督量和滑动窗口。GitHub 文件页可查看源码或下载文件。

### 合成回归测试

在仓库根目录执行。测试使用临时目录和模拟记录，不启动正式作业。

```bash
python -X utf8 -B scripts/test_formal.py
python -X utf8 -B r2/r2_20261216T031400Z/scripts/test_r2analysis.py
python -X utf8 -B r2/r2_20261216T031400Z/scripts/test_five.py
```

这三组共 14 项，覆盖错误恢复点、回退、重复和篡改记录、有效集、不同簇大小、教师补充评测与差距弥合率。涉及 PyTorch 的其他测试与 Linux 沙盒检查需要正式运行环境。

## 2. 区分归档与运行目录

- [FILES.json](../provenance/FILES.json) 对每份归档材料分别记录来源、原始 SHA-256、路径替换次数和当前 SHA-256。为保留日志行尾与散列，Git 不自动转换文本换行。
- [原包清单](../provenance/ORIGINAL_SHA256SUMS.txt) 和 [ZIP 摘要](../provenance/R2_ARCHIVE.sha256) 对应原交付包。原包首页保存在 [ARCHIVE.md](../ARCHIVE.md)。其中第一轮主报告和审计是作业退出前的预算快照，保存在 [reports/originals/](../reports/originals/)。[R1 报告](../reports/FINAL_REPORT.md)与[审计](../reports/EXPERIMENT_AUDIT.md)使用作业退出后结算版，实验成绩一致。原 R1 预算见 [runtime_budget.json](../runs/p3/runtime_budget.json)。
- 仓库把 39 个文件中的服务器项目绝对路径替换为 `/opt/dataagent-opd`。历史计划、日志和报告内部引用的 SHA-256 保留原值。因路径变化，当前 R2 计划与当年的 `plan.sha256` 字节级不同。知晓服务器原始项目根目录时，可在本机临时设置环境变量 `OPD_ORIGINAL_ROOT` 再运行复核脚本。它只在内存中反向替换并校验原摘要，不会写入原路径。
- [交付复核](../provenance/DELIVERY_AUDIT.json)的时间截止到完成收包。五组报告中的预算快照截止到生成报告，打包和传输时长另计。两个时间点分别为北京时间 2026-12-17 20:37:57 和 20:36:06。
- 仓库只保存权重、优化器和沙盒的核验记录。脚本可以检查这些记录与正式结果引用的摘要是否相符。重算大张量散列、重新打分或检查原始轨迹需要外部资产。

## 3. 在独立的 Linux 工作目录重建依赖

原实验依赖 Linux x86_64、Python 3.11、带降权及 seccomp 能力的隔离容器、8 张约 20 GiB 的逻辑设备。原始工作目录带有已完成的守护状态、冻结计划及绝对截止。**请将归档作为只读证据，在单独的运行目录申请新预算、生成新运行编号和计划。** 直接在旧编号上执行训练入口会触发完整性或截止检查。

1. **模型和环境**　查看 [P0 复核说明](../P0_REPRODUCTION.md)、[主环境版本](../manifests/runtime.txt)、[评分环境版本](../manifests/grader.txt)、[依赖校验](../manifests/wheels.json)。训练环境使用 torch 2.8.0、transformers 5.8.1。主环境、评分器和受限 Python 执行环境各自独立。按 [2B](../manifests/2B.json) 与 [9B](../manifests/9B.json) 清单校验模型版本和各分片。
2. **上游源码**　获取[固定 OpenEnv ZIP](https://github.com/openenv/OpenEnv/archive/00b0ed50fe62a115e7ac6177a0419d2b05faa5f1.zip) 和[固定 TRL ZIP](https://github.com/huggingface/trl/archive/89c004d654083c4df565d0bb6200c5a31dcf4d60.zip)。以下命令对完整清单做 SHA-256 校验，选取通过验证的文件写入新目录。省略 `--out` 可只校验。目录中有示例节选，运行 TRL 还需恢复其依赖源码。
3. **数据**　参考 [P1 冻结协议](../reports/P1_DATA_ENV.md)、[来源审计](../manifests/data_leakage_audit.md)和[重建说明](../rebuild/README_DATA.md)。需有权访问固定版本题表和原始输入。先校验题表、文件指纹、来源隔离和沙盒，再加载模型。仓库未分发 Parquet、数据分包或测试答案。
4. **R1**　[第一轮执行顺序](../README_REPRODUCTION.md)记录 P2 吞吐与恢复探针、[冻结配置](../configs/formal.json)、[正式计划](../runs/p3/p3_1797356122/plan.json)与执行入口。原作业采用全参数学生和冻结教师。更换机器后测算出的候选数可能不同。
5. **R2**　[续训说明](../r2/r2_20261216T031400Z/reports/REPRODUCE.md)和[补充协议](../r2/r2_20261216T031400Z/t0/plan.json)记录原始顺序。完整延续需要三个独立的 R1 终态，含 FP32 主权重、AdamW 动量、调度、RNG、任务游标和批次边界。应对齐共同档位 192、320、448、512、576、640、704、720 及其尾批规则。教师独立评测在训练锁权后执行。

```bash
python -I -B tools/rebuild_upstream.py --openenv OpenEnv.zip --trl trl.zip --out local/upstream
```

上游校验脚本只读取本地压缩包，输出目录必须为新目录。完整实验需要把校验通过的源码放到新工作区的 `upstream/`。另见[第三方许可](../THIRD_PARTY.md)。

## 4. 核查原始权重与执行记录

在保留真实原路径、检查点和训练记录的服务器副本中，可按 [R2 复现命令](../r2/r2_20261216T031400Z/reports/REPRODUCE.md) 调用 `postcheck.py`、`trainaudit.py`、`r2analysis.py` 和 `five.py`。部分脚本会写入分析文件，复核时使用副本。原训练脚本的完整性检查需要还原当时的环境与路径，不能用路径替换后的计划冒充原冻结文件。

原始训练状态和推理导出的位置见[模型清单](../r2/r2_20261216T031400Z/reports/STUDENT_REPORT.md)。其中以 `/opt/dataagent-opd/` 开头的部分代表服务器项目根目录。以下四份记录适合核对张量数量、实际步数、FP32 主副本、AdamW 及逐张量 BF16 导出的一致性。

[原始权重文件](../r2/r2_20261216T031400Z/control/verified_originals.json) · [B1](../r2/r2_20261216T031400Z/control/verified_B1.json) · [A1](../r2/r2_20261216T031400Z/control/verified_A1.json) · [A2](../r2/r2_20261216T031400Z/control/verified_A2.json)
