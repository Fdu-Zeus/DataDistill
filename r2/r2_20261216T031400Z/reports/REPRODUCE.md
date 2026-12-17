# 复现说明

项目根目录为 /opt/dataagent-opd 。运行编号为 r2_20261216T031400Z，R1 为 p3_1797356122。配置见 plan.json，补充运行时记录见 control/runtime311.json，逐次决策见 logs/decisions.jsonl。快照包含模型文件清单、完整版本指纹、原有评分器、环境与本轮代码。大模型、训练状态、输入数据和原始轨迹保留在服务器。

## 复核现有结果

在保留原始轨迹的服务器项目根目录运行以下命令。已归档的统计文件会按原口径重新生成，建议在副本进行。离线包可按 SHA256SUMS.txt 校验每个文件。

    cd /opt/dataagent-opd
    D=r2/r2_20261216T031400Z
    sha256sum "$D/plan.json"
    .runtime/bin/python -B "$D/scripts/trainaudit.py"
    .runtime/bin/python -B "$D/scripts/r2analysis.py"
    .runtime/bin/python -B "$D/scripts/postcheck.py" originals
    for g in B1 A1 A2
    do
        .runtime/bin/python -B "$D/scripts/postcheck.py" "$g"
    done

## 追溯训练

原项目源版本为 d2a7a3a68e925236148357c58dbb3406feca82f2，TRL 为 89c004d654083c4df565d0bb6200c5a31dcf4d60。候选、开发测试及补充清单在 manifests 下。任务种子等于 42 加全局零起始序号。冻结的所有组使用 4096 个整条后缀 token、最多十个助手轮和九次 Python。采用单卡学生、双卡冻结教师和五卡 FP32 主权重与 AdamW 分片。B1 生成阶段用逻辑卡 1、2 和 6、7。A1、A2 同步在线采样，分别对首轮和全程助手生成位置计算反向 KL。

原执行顺序为 r2data.py、r2infra.py、各组 parent.py、pair.py 非正式探针、freeze.py，随后 watch.py 调用 control.py。已完成运行禁止在原目录重复启动。以下是本轮采用的兼容入口，在独立新目录、独立新预算且完整复核各项父文件后才能用于新的实验。按实测时间扩量可能得到不同档位。原实际共同档位为 [192, 320, 448, 512, 576, 640, 704, 720]，完全对齐时应固定这些边界和尾批。

    chmod 700 "$D/scripts/runtime311.py"
    "$D/scripts/runtime311.py" check
    "$D/scripts/runtime311.py" -B -u "$D/scripts/watch.py"
    
本轮只在首个训练阶段的示范完成后做过一次解释器交接。handover.py 绑定当次进程号，仅为历史记录，复现时无需再次执行。后续恢复只接受原运行匹配的计划及本组校验状态。没有外部服务和付费 API。

## 增补教师评测

相同项目根、数据和所有模型文件保持可用时，在新实验中先执行 supplement.py 冻结独立协议，再用原项目 Python 运行 teacherwatch.py。只在训练结束并锁权后，守护程序才会调用 teacher.py run。每个任务均有独占认领文件。旧目录禁止复跑。设备与时间证据在 t0 目录。原四组计划和代码的哈希仍按 plan.json 校验。

已有全部原始轨迹时，CPU 复核命令如下。

    .runtime/bin/python -B "$D/scripts/five.py"
    .runtime/bin/python -B "$D/scripts/rounds.py"
    .runtime/bin/python -B "$D/scripts/curves.py" server

对外轻量包只含统计明细和脱敏轨迹证据。服务器保留 T0 原始评测记录 t0/eval、逐题认领及学生 eval 和 train 的原始轨迹。学习率、工具、数据来源、角色掩码和模型哈希见两份方案与审计表。
