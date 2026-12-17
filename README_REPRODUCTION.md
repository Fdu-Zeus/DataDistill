# DataAgent-OPD 复现、运行与恢复

在独立项目根目录运行命令，使用 Linux x86_64、Python 3.11、具备 chroot、降权和 seccomp 权限的现有容器，始终保留 Python 断言。项目不需要模型 API 凭证。正式训练和探针须共用同一预算账本、排他锁和绝对截止。旧的 P0 入口不用于正式阶段。

## 只读查进度

```bash
cd /opt/dataagent-opd
cat runs/p3/watchdog.json
cat runs/p3/state.json
tail -n 16 "$(python -c 'import json; print(json.load(open("runs/p3/watchdog.json"))["job"]["log"])')"
```

`state.json` 为最近一个阶段，`watchdog.json` 记录任务是否仍在运行、进程号、日志、可用时间和退出码。守护进程约每 15 秒刷新预算，操作窗口依据采样到的阶段和对应参与设备估算，包含等待和 CPU 工作，不能推断独占物理卡利用率。账本用全部八卡连续分配作保守上界。40 小时预警，首次连接后 48 小时为最终上限，预先留出清理时间。保留评测窗口不能满足时保存并停下。不重复开启已完成作业。

## 输入和依赖

P0 的输入、上游源包、固定模型 revision、安装 wheel 哈希及审计原始命令见 [独立历史说明](P0_REPRODUCTION.md)。旧说明只供重建参考，不要在活跃作业上重复运行旧的预算或写入命令。运行环境 `.runtime` 和 `.grader` 位于本机私有临时盘，共享目录保存依赖清单和模型原件。容器重建需按清单恢复两个虚拟环境。教师和学生使用 `cache/fast_models/Qwen3.5-{9B,2B}` 本地快速副本，副本目录不存在则回到同名共享盘原件。加载后比对实际语言参数哈希。

- P1 输入重建说明和脚本位于 `runs/p1/rebuild`，代码归档另存于 `rebuild`。四份数据分包和元数据包原始内容单独存放，服务端 `python -B scripts/verify_data.py` 只接受已固定的包和散列。在新路径重建数据先检查版本和清单，禁止用不同内容覆盖已有记录。
- 建立判分环境时在新目录用 `.bootstrap/bin/uv venv --python /opt/conda/bin/python .grader`，再用 `.bootstrap/bin/uv pip install --python .grader/bin/python --only-binary :all: -r manifests/grader.txt`。执行器独立使用 /opt/conda/bin/python。P1 进行真实模型操作之前必须先验收受限子进程。模型执行期间没有到外部模型服务的调用。
- 原始模型、数据文件和运行记录不进入源码仓库。可在其他目录用 `git clone phase-source.bundle DataAgent-source` 复查代码，版本见 `phase_commit.txt`。运行所需的上游源码、校验清单、数据和原始时间账本需要分别保存。

## 从检查到正式运行

以下指令记录本次使用顺序。正在运行的项目无需重复执行。P2 步骤只适用于具有初始化账本、P0 和 P1 证据的新复现实验。不要覆盖已有的计划、测试记录或预算起点。首次短测与扩大长度诊断都仅使用训练池。

```bash
umask 077
/opt/conda/bin/python -B scripts/sandbox_tests.py
/opt/conda/bin/python -B scripts/test_formal.py
python scripts/guard.py p2lite
python scripts/guard.py p2
python scripts/guard.py p2len
.runtime/bin/python -B scripts/make_plan.py
cat reports/FORMAL_EXPERIMENT_PLAN.md
nohup setsid /opt/conda/bin/python -u scripts/guard.py p3 </dev/null >runs/p3/launcher.log 2>&1 &
```

脚本 `make_plan.py` 依据该次吞吐反推题量。精确重复同一方案需保留已冻结的 configs、原始权重、证据和哈希，不能重新测算后把不同题量的运行混在一起。正式作业不按开发成绩换点或重训。B1 示范逐块保存，来自独立冻结教师。A1 和 A2 每批由正在训练的同一份 BF16 参数采样，在相同前缀上执行全词表反向 KL，输入不做重新分词。两批之间同步复制更新后的 FP32 主副本。先算实际有效标签数再对梯度加权。共享输出头仅进优化器一次。

## 检查点与故障恢复

`checkpoints/formal_<原始运行名>/<组>/state.pt` 保存 FP32 主参数、优化器、调度、RNG、游标、曝光和配置，最新点以原子替换提交。组末 `model/` 为 Transformers 推理导出。终评由主参数转回 BF16，逐个验证训练结束时的模型哈希。仅可加载本项目可信状态文件。真实 P2 冷恢复验证覆盖模型、优化器矩、步数、调度和随机数。合成测试独立检查编排、过期计划、未提交批次回退和评测续写。

守护进程仅对日志能确认的虚拟显存记账下溢允许每组一次冷恢复。其他故障会留下退出码。已停机且最后一个进程退出并正常对账、剩余预算充足时，可在相同冻结方案下使用以下命令续跑。恢复会保留已经完成的组和正式评测行，重做最近恢复点之后未提交的训练批次，旧记录归档。未闭合的账本、损坏文件、哈希变化或已完成运行会被拒绝。

```bash
original=$(python -c 'import json; print(next(x["tag"] for x in json.load(open("runtime_budget.json"))["jobs"] if x["probe"]=="p3"))')
OPD_RESUME="$original" nohup setsid /opt/conda/bin/python -u scripts/guard.py p3 </dev/null >"runs/p3/resume_$(date +%s).log" 2>&1 &
```

训练记录见运行目录内的 `*_steps.jsonl`、`*_rollouts.jsonl`、`B1_demos.jsonl` 和 `training.json`。评测每组每个分区一个 JSONL。组间比较见 `summary.json`、`paired.json`。运行后先核对退出码和任务覆盖，再解读报告。公开展示请移除原始样本、工具输出和不允许转发的内容。
