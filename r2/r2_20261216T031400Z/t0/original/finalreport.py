"""Compile the offline final Chinese overview from verified files."""
from r2base import *
from r2analysis import _comparison,score
verify()
b=read(D/'runtime_budget.json')
assert b['watch_status']=='completed' and sha('runtime_budget.json')==P['prior_budget_sha']
a=read(D/'analysis/training.json');r=read(D/'results.json');lock=read(D/'final_lock.json')
n=lock['n'];ad=n-P['start'];assert a['n']==r['n']==n and a['plan']==r['plan_sha256']==H
audit=read(D/'manifests/r2_data_audit.json')
test=r['R2']['test'];cross=r['cross_round']['test']
t=now()
assert t<end and len(lines(D/'logs/common.jsonl'))>0
budget=dict(origin=origin,controller_last_update=b['updated_utc'],report_time=iso(t),report_time_beijing=iso(t,8),
    elapsed_h=(t-origin['start'])/3600,remaining_h=(end-t)/3600,device_work_h=b['work_gpu_h_including_probe'],
    reserved_gpu_h=(t-origin['start'])*8/3600,measured_to='report generation, excludes archive and network transfer',paid_api_usd=0)
atomic(D/'analysis/budget_to_report.json',budget)
stages=[v['n'] for v in lines(D/'logs/common.jsonl')]
text=['# DataAgent-OPD 第二轮扩量实验','',
 f'三组从 R1 各自终态继续训练，累计 **{n} 道不同候选题**，实际新增 {ad} 道。共有 {audit["prefix_stats"][str(n)]["clusters"]} 个来源簇。四组完成 38 道开发题和 85 道测试题的统一复测，共 492 个位置。',
 '',f'共同档位依次为 {"、".join(map(str,stages))} 题。最终档按剩余时间选定，先锁定四组权重哈希，再开始统一评测。B1 严格按顺序读取教师示范，A1 和 A2 使用各自当前策略在线采样。历史 64 题只计一次，阶段末提交尾批，训练过程与一次不间断运行存在差异。','',
 '| 组别 | 有效轨迹 新增 / 累计 | 更新 新增 / 累计 | 监督 token 新增 / 累计 |','|---|---:|---:|---:|']
for g in A:
    m=a['groups'][g];text.append('| '+g+' | '+' | '.join(f"{m['added'][k]:,} / {m['cumulative'][k]:,}" for k in ('exposures','steps','loss_tokens'))+' |')
text+=['','## 测试复测','',
 '| 组别 | 四组共同有效 | 本组环境有效 | 全 85 题保守 | 八组共同题改善 / 退化 / 不变 |','|---|---:|---:|---:|---:|']
for g in GROUPS:
    z=test['groups'][g];q=cross['pairs']['R2_'+g+'-R1_'+g]
    text.append(f"| {g} | {score(z['common'])} | {score(z['valid'])} | {score(z['conservative'])} | {q['improved']} / {q['regressed']} / {q['both_success']+q['both_fail']} |")
text+=['',f'跨轮比较统一使用两轮四组都有效的 {cross["common_n"]} 道同题。B0 未更新，便于判断两轮执行环境变化的影响。保守口径将基础设施故障暂计未成功。','']
for g in ['B1','A1','B0']:text+=[_comparison('A2 相对 '+g,test['pairs']['A2-'+g]),'']
b2=test['groups']['A2']['behavior']
text+=[f'R1 的 A2 轮次耗尽是 36/81，R2 是 {b2["turn_limit"]}/{b2["n"]}，分母为各自环境有效轨迹。重复工具调用、连续报错、提前出现可用结果和反例见 [逐轮证据](TRAJECTORY_ANALYSIS.md)。',
 '',f'来源簇配对 bootstrap 使用 seed 42，重采样 5,000 次。区间仅描述本次抽取任务的波动。扩量改变了任务数和更新次数，监督范围也影响每题的监督量。R2 统一预载了通用数值依赖，跨轮变化可能包含执行环境差异。原测试集已经看过，不能作为新来源评测。',
 '',f'补充诊断完成 {r["R2"].get("diagnostic",{}).get("assigned",0)} 道共同候选。独立预留的诊断题取自训练来源，参考标签未经独立复算，结果与原测试分开。详见 [复测与配对结果](RESULTS.md)。',
 '','## 资源和核验','',
 f'预算起点 {origin["start_beijing"]}，截止 {origin["deadline_beijing"]}。截至本报告生成时 {iso(t,8)}，累计 {budget["elapsed_h"]:.3f} 小时，剩余 {budget["remaining_h"]:.3f} 小时。八卡连续预留上界 {budget["reserved_gpu_h"]:.2f} GPU·h。按阶段声明设备计时并计入探针推理的设备时长为 {budget["device_work_h"]:.2f} GPU·h，包含加载和等待，不能当作 GPU 内核活跃时间。打包和网络下载另计。付费 API 为零。','',
 'R1 通过审核的训练池有 2,632 题。保留历史 64 题，其中第 37 题曾与短测中的不同问题共享输入。新增任务排除了全部探针关联簇。训练、评测及新增来源隔离证据见 manifests/r2_data_audit.json。','',
 'B1 采用两份冻结教师并发生成，探针串行 91.28 秒，并行 46.42 秒。R2 的 Python 缺失内存文件接口，首个参数更新前增加了仅用于检查点缓存的系统库绑定，原计划与代码哈希保持不变。','',
 f'原计划 {H1}。本轮计划 {H}。正式结果文件见 [训练审计](TRAINING_AUDIT.md)、[故障复核](INFRA_AUDIT.md) 和 [复现说明](REPRODUCE.md)。','',
 '## 权重位置及命名参数 SHA-256','']
for g in GROUPS:
    v=read(D/'exports'/(g+'.json'));assert lock['hashes'][g]==v['bf16']
    text+=['- '+g+'　'+v['path'],'  - BF16　'+v['bf16']]
    if g in A:
        w=read(D/'control'/('verified_'+g+'.json'));assert w['bf16']==v['bf16'] and w['all_finite']
        text+=['  - FP32　'+w['master'],'  - AdamW 动量　'+w['moments'],'  - 恢复点　'+w['checkpoint']['path'],'  - 恢复点文件　'+w['checkpoint']['sha256']]
text+=['','权重留在服务器。原始逐题轨迹位于 train 和 eval 目录，轻量包只保留审计所需明细。']
(D/'reports/FINAL_REPORT.md').write_text('\n'.join(text)+'\n')
repro=f"""# 复现说明

项目根目录为 {ROOT} 。运行编号为 {D.name}，R1 为 {OLD}。配置见 plan.json，补充运行时记录见 control/runtime311.json，逐次决策见 logs/decisions.jsonl。快照包含模型文件清单、完整版本指纹、原有评分器、环境与本轮代码。大模型、训练状态、输入数据和原始轨迹保留在服务器。

## 复核现有结果

在保留原始轨迹的服务器项目根目录运行以下命令。已归档的统计文件会按原口径重新生成，建议在副本进行。离线包可按 SHA256SUMS.txt 校验每个文件。

    cd {ROOT}
    D={D.relative_to(ROOT)}
    sha256sum "$D/plan.json"
    .runtime/bin/python -B "$D/scripts/trainaudit.py"
    .runtime/bin/python -B "$D/scripts/r2analysis.py"
    .runtime/bin/python -B "$D/scripts/postcheck.py" originals
    for g in B1 A1 A2
    do
        .runtime/bin/python -B "$D/scripts/postcheck.py" "$g"
    done

## 追溯训练

原项目源版本为 {Path('phase_commit.txt').read_text().strip()}，TRL 为 {P['trl']}。候选、开发测试及补充清单在 manifests 下。任务种子等于 42 加全局零起始序号。冻结的所有组使用 4096 个整条后缀 token、最多十个助手轮和九次 Python。采用单卡学生、双卡冻结教师和五卡 FP32 主权重与 AdamW 分片。B1 生成阶段用逻辑卡 1、2 和 6、7。A1、A2 同步在线采样，分别对首轮和全程助手生成位置计算反向 KL。

原执行顺序为 r2data.py、r2infra.py、各组 parent.py、pair.py 非正式探针、freeze.py，随后 watch.py 调用 control.py。已完成运行禁止在原目录重复启动。以下是本轮采用的兼容入口，在独立新目录、独立新预算且完整复核各项父文件后才能用于新的实验。按实测时间扩量可能得到不同档位。原实际共同档位为 {stages}，完全对齐时应固定这些边界和尾批。

    chmod 700 "$D/scripts/runtime311.py"
    "$D/scripts/runtime311.py" check
    "$D/scripts/runtime311.py" -B -u "$D/scripts/watch.py"
    
本轮只在首个训练阶段的示范完成后做过一次解释器交接。handover.py 绑定当次进程号，仅为历史记录，复现时无需再次执行。后续恢复只接受原运行匹配的计划及本组校验状态。没有外部服务和付费 API。
"""
(D/'reports/REPRODUCE.md').write_text(repro)
print('verified report',n,sha(D/'reports/FINAL_REPORT.md'))
