"""Freeze a costed plan from the passing smoke, before P3. Does not open a dev or test question."""
import os,sys,statistics,math,time,hashlib
from corpus import *
from pathlib import Path
from statistics import mean
def p(v,q):
    a=sorted(v)
    return a[math.ceil(len(a)*q)-1]
def stats(a):
    return '%.2f / %.2f / %.2f'%(mean(a),p(a,.5),p(a,.9))
def main():
    b=read('runtime_budget.json')
    assert not any(z['probe']=='p3' for z in b['jobs']) and __debug__
    z=b['jobs'][-1];assert z['probe']=='p2len' and z['exit_code']==0
    L=R/'runs/p2'/z['tag'];m=read(L/'inputs.json');l=read(L/'lengths.json');stress=read(L/'stress.json')
    assert stress['steps']==0 and len(stress['backward'])==2 and max(stress['peak_mib'])<20480
    j=next(j for j in b['jobs'] if j.get('tag')==m['smoke'])
    assert j['probe']=='p2' and j['exit_code']==0
    D=R/'runs/p2'/j['tag'];r=read(D/'summary.json');u=read(D/'update.json')
    rows=events(D/'records.jsonl')
    actor=[v for v in rows if v['who']=='student']
    assert all(v['task_id'] in r['ids'] for v in rows)
    assert r['student_before']!=r['student_after'] and r['teacher_before']==r['teacher_after']
    assert r['checkpoint']['rng_match'] and r['checkpoint']['moments_match'] and r['checkpoint']['actor_match']
    assert r['checkpoint']['master_match'] and r['checkpoint']['fresh_process']
    assert r['teacher_successes'] and r['b1_step_s'] and len(rows)>=4
    assert u['optimizer_step']==1 and read(D/'b1_update.json')['optimizer_step']==1
    assert any(v['stats']['python_calls']>0 and v['stats']['turns']>1 for v in actor)
    assert read('runs/p1/sandbox_v2.log')['ok'] and len(read('runs/p2/kernel_pass.json'))==4
    assert all(v['stats']['env_failure']==False for v in rows)
    assert any(v['who']=='teacher' and v['success'] and v['stats']['python_calls']>v['stats']['python_errors'] for v in rows)
    excluded=r['ids']+m['ids']
    assert len(set(excluded))==len(excluded) and m['student']==r['student_before'] and m['teacher']==r['teacher_before']
    c=Corpus();assert set(excluded)<=set(c.ids['train'])
    pool=[i for i in c.order() if i not in excluded]
    # Preserve evaluation and setup first. Observations here are too few to fit a distribution.
    S=max(25,p(r['student_seconds'],.9),p(r['eval_seconds'],.9),l['sample']['wall'])
    T=max(40,p(r['teacher_seconds'],.9),l['teacher']['wall'])
    U=max(10,r['a2_step_s']*2/len(actor),sum(v['seconds'] for v in stress['backward'])+3)
    V=max(5,r['b1_step_s']*2)
    greedy_times=[x['stats']['wall_seconds'] for x in events(L/'records.jsonl') if x['who']=='greedy']
    E=max(35,p(r['eval_seconds'],.9)*1.8,mean(greedy_times)*1.5,mean(greedy_times)+2*statistics.stdev(greedy_times)/math.sqrt(len(greedy_times)))
    C=max(30,r['checkpoint']['seconds']*1.35)
    eval_count=4*(len(c.ids['dev'])+len(c.ids['test']))
    eval_s=E*eval_count
    setup=max(1200,6*r['load_and_verify_s'])
    reserve=3*3600
    save_s=15*C+600
    train_per=1.45*(T+2*S+U+V/2+4)
    available=b['windows'][0]['start']+40*3600-time.time()
    alloc=available-eval_s-setup-save_s-reserve
    n=int(min(len(pool),max(0,alloc/train_per)))//8*8
    total=n*train_per+eval_s+setup+save_s+reserve
    ids=pool[:n]
    fits=n>=16 and total<available
    files=[str(x) for x in sorted(Path('scripts').glob('*.py'))]+['manifests/'+k for k in ('data_manifest.json','dev_ids.json','test_ids.json','train_ids.json','model_files.json','runtime.txt','grader.txt','source_files.json')]
    files.extend(['upstream/envs/data_analysis_env/'+k for k in ('answers.py','server/grader.py','server/session.py','server/tasks.py')])
    trl='upstream/trl-89c004d654083c4df565d0bb6200c5a31dcf4d60/trl/'
    files.extend([trl+k for k in ('trainer/distillation_trainer.py','kernels/chunked_divergence.py','kernels/chunked_logprob.py')])
    files.extend(['upstream/envs/data_analysis_env/server/sandbox.py','manifests/data.json','phase_commit.txt'])
    plan=dict(seed=42,student='Qwen/Qwen3.5-2B',teacher='Qwen/Qwen3.5-9B',smoke_run=r['run'],length_run=z['tag'],max_tokens=l['selected'],max_turns=r['turns'],
              groups=['B0','B1','A1','A2'],ids=ids,n=n,eval_count=eval_count,lr=2e-6,accumulation=2,micro_batch=1,
              save_every=max(2,n//8),demo_block=2,eval_ids={k:c.ids[k] for k in ('dev','test')},smoke_excluded=excluded,
              optimizer={'type':'AdamW','betas':[0.9,0.999],'eps':1e-8,'weight_decay':0.,'clip':1.,'scheduler':'constant'},
              decoding={'train_OPD':'sample','B1_and_eval':'greedy','top_k':0,'top_p':1.,'temperature':1.,'thinking':False},
              max_python_calls=9,tool_output_chars=2000,loss={'beta':1.,'temperature':1.,'opd':'reverse_KL','vocab':'full'},
              teacher_hash=r['teacher_before'],student_hash=r['student_before'],fits=fits,
              seconds=dict(eval_episode=E,evaluation=eval_s,setup=setup,checkpoints=save_s,reserve=reserve,
                           projected_training=n*train_per,train_per_candidate=train_per,student=S,teacher=T,opd_step=U,sft_step=V,save=C),
              forecast_seconds=total,launch_budget_to_40h_s=available,hashes={f:digest(f) for f in files})
    save('configs/formal.json',plan)
    for k in plan['groups']:
        save('configs/'+k+'.json',dict(group=k,seed=42,model=plan['student'],base=digest('configs/formal.json'),
             training=k!='B0',supervision={'B0':'none','B1':'successful teacher assistant CE','A1':'first student turn reverse KL','A2':'all student turns reverse KL'}[k]))
    ver=u['verification']
    by_layer=len(ver['layers'])
    details=read('runs/p2/kernel_pass.json')
    telemetry=[]
    for key in ('all','sample','greedy','teacher','easy','medium','hard'):
        a=l[key]
        telemetry.append(f"| {key} | {a['n']} | {a['p50']} | {a['p90']} | {a['p95']} | {a['maximum']} | {a['gen']:.1f} | {a['obs']:.1f} | {a['fraction']:.1%} | {a['long']} | {a['cap_hits']} | {a['wall']:.1f} | {a['wall_p90']:.1f} |")
    lengths='\n'.join(telemetry)
    sm=f"""# P2 | 小规模训练与预算依据

## 验收结论

本次运行 `{r['run']}` 的证据保存在 `runs/p2/{r['run']}/`。仅使用训练池 {', '.join(r['ids'])}，全部从正式训练 ID 排除。短测不作为正式结果。A2 和 B1 各完成一次 optimizer step。A1 的监督范围已用掩码和 GPU 数值测试核对，没有另做一次模型更新。历史失败均保留在账本和原始日志。

学生语言主干 1,881,825,088 个参数，未载入视觉编码器与 MTP。主参数与 AdamW 均分散放置在逻辑卡 3–7，当前生成策略为主参数的 BF16 副本，位于卡 0。教师语言参数 8,953,803,264，按层切至卡 1、2，在卡 0 保留冻结的输出矩阵用于分块计算。没有使用 LoRA、量化、ZeRO、FSDP 或 vLLM。共享 vGPU 的 NCCL 启动和标量同步抖动大，单进程采用逐卡放置和优化器分片以避免不同 episode 长度导致的集合通信等待。未做这几种分片方案的吞吐对比。

## 轨迹与梯度

- A2 使用 {len(actor)} 道学生真实交互，生成 {u['student_generated_tokens']} token、教师完整上下文 {u['teacher_context_tokens']} token、实际分布监督 {u['loss_tokens']} token。利用原始采样 ID 和角色数组，取目标位之前的 hidden state。外部观察保留在输入中。没有通过奖励反传。
- 采用官方 TRL _chunked_divergence_loss，beta=1、T=1、全词表反向 KL。选择上游 torch 后端和 128 位置小块，按 mask 先筛位置。用独立 FP32 稠密参考对照跨词表块的 FP32、BF16 正反向。最大标量误差 {max(x['loss_error'] for x in details):.3g}，最大梯度相对 L2 误差 {max(max(x['gradient_relative_errors']) for x in details):.4g}。见 runs/p2/kernel_pass.json。
- 训练损失 {u['loss']:.6g}，裁剪前梯度范数 {u['grad_norm']:.6g}。{u['gradient_tensors']} 个参数张量均存在梯度。按共享嵌入、decoder 层及末端归一化分组，{by_layer} 个主要组均有正梯度和真实更新。BF16 前向权重有 {sum(ver['changed_bf16_elements'].values()):,} 个元素产生可表示变化。首步 FP32 主副本有 {sum(x>0 for x in ver['fp32_max_delta'].values())} 个张量实际改变，BF16 可见变化的张量数为 {sum(x>0 for x in ver['changed_bf16_elements'].values())}。末端归一化 FP32 最大改变量 {ver['fp32_max_delta']['model.norm.weight']:.6g}，BF16 改变元素数 {ver['changed_bf16_elements']['model.norm.weight']}。各张量记录见 update.json。
- 学生 SHA-256 从 `{r['student_before']}` 变为 `{r['student_after']}`。教师 `{r['teacher_before']}` 前后相同、无梯度且不在优化器。A2 实际保存 {r['checkpoint']['bytes']:,} 字节，写盘 {r['checkpoint']['seconds']:.2f} 秒。另起新进程，重新加载再清零学生并重建优化器，恢复并复核 BF16 和 FP32 权重、Adam 一二阶矩、步数、调度与 Python/NumPy/Torch/CUDA RNG 共耗时 {r['checkpoint']['restore_validate_s']:.2f} 秒。未进行跨节点恢复。初次同进程释放多卡缓存后 HAMI 报负占用，改用独立进程恢复。此前另有一次更新后检查对 BF16 的要求过严，所有尝试均计入预算。

## 时间与占用

| 项目 | 实测 |
|---|---|
| 冷加载与初次校验 | {r['load_and_verify_s']:.2f} 秒 |
| 学生采样，均值 / 最近秩 P50 / P90 | {stats(r['student_seconds'])} 秒 |
| 教师演示，均值 / 最近秩 P50 / P90 | {stats(r['teacher_seconds'])} 秒 |
| 独立贪心推理，训练题诊断 | {stats(r['eval_seconds'])} 秒 |
| 所有诊断轨迹均值 / P50 / P90 | {stats([v['stats']['wall_seconds'] for v in rows])} 秒 |
| 贪心诊断单题倒数 | {3600/mean(r['eval_seconds']):.2f} 题/小时，仅描述一次 |
| 教师成功 / 尝试 | {r['teacher_successes']} / {len(r['teacher_seconds'])} |
| 每条平均生成 / 实际执行 Python | {mean(v['stats']['generated_tokens'] for v in rows):.1f} token / {mean(v['stats']['python_calls'] for v in rows):.2f} 次 |
| 沙盒累计子进程 CPU 秒 | {sum(v['stats']['cpu_seconds'] or 0 for v in rows):.3f} |
| A2 / B1 更新含审计 | {r['a2_step_s']:.2f} / {r['b1_step_s']:.2f} 秒 |
| 每卡峰值 allocated MiB | {r['peak_mib']} |
| 每卡峰值 reserved MiB | {r['reserved_mib']} |
| 训练进程最大 RSS | {r['host_max_rss_mib']/1024:.2f} GiB |
| 本次成功短测进程与八卡上界 | {j['seconds']:.2f} 秒，{j['seconds']*8/3600:.3f} 逻辑 GPU-hours |

首次短测只含一次独立贪心推理。后续探针扩大到 18 道训练题。分位数只是这些观测的描述，不能视作总体尾部。B1 成功个数仅用于确认存在可用的真实示范。环境合成测试可同时容纳两个会话，正式训练按单会话串行运行。用全部预算的一部分估计正式时间，详见正式方案和 configs/formal.json。

## 完整交互长度复测

1,280 是首次短测的整条后缀上限，初始 prompt 另计，续轮模板、工具观察、助手生成及停止符全部消耗后缀。第二次诊断 `{z['tag']}` 在未用于首次短测的训练来源簇中用固定抽样种子 7142 每档取 6 题，每题分别让原始学生采样和贪心，再让教师在每档的首题贪心。共 39 条，含 {l['excluded_faults']} 条环境故障，不用判分结果选上限。18 个任务全部从正式训练排除。诊断后缀上限 {l['limit']}，其余工具与轮次不变。下表中非目标为观察和续轮模板，百分比按汇总 token 计算，单位为 token 或秒。参与者跨卡并行，逐条时间包括资源争用。

| 口径 | 有效 | P50 | P90 | P95 | 最大 | 平均生成 | 平均非目标 | 非目标占比 | 超 1280 | 触顶 | 均秒 | P90 秒 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{lengths}

有 {l['long_with_answer']} 条轨迹的实际后缀超过原上限且给出了答案。这是长度覆盖检查，不能推断调整上限会带来同等数量的成功。每档题量相同，同题有重复解码，不代表原分布。触顶轨迹有右删失，某些工具反馈因放不下会整段舍弃。正式值选全样本 P95 的 1.125 倍与各解码组 P90 和 1,280 的最大者，按 256 向上取整，封顶 4,096。结果为 **{l['selected']}**，仍有 {l['residual']} 条已知超界或触顶。测试和开发未参与。
    
选取实测总输入最长的两条学生采样，超正式上限者按相同种子重跑。实际序列长度 {[x['seq'] for x in stress['backward']]}，两次 A2 反传累积，无优化器更新，各卡峰值 allocated MiB 为 {stress['peak_mib']}，reserved MiB 为 {stress['reserved_mib']}。不能保证所有未知序列均无 OOM。诊断作业耗时 {z['seconds']:.1f} 秒，计费上界 {z['seconds']*8/3600:.3f} 逻辑 GPU-hours。"""
    (R/'reports/P2_SMOKE_AND_BUDGET.md').write_text(sm)
    report=f"""# 正式实验冻结方案 | {('满足启动预算' if fits else '停止，不满足可用预算')}

用户已明确批准 P1、P2 和 P3。预算和安全门槛仍独立生效。方案哈希 `{digest('configs/formal.json')}`。代码版本见 phase_commit.txt 和 phase-source.bundle。训练 ID（按顺序）、开发及测试 ID 与全部脚本哈希固定在 [formal.json](../configs/formal.json)。代码和依赖变更后必须重新核对。

- 学生 Qwen/Qwen3.5-2B，15852e8c16360a2fea060d615a32b45270f8a8fc，训练全部 1,881,825,088 个语言参数。教师 Qwen/Qwen3.5-9B，c202236235762e1c871ad0ccb60c8ee5ba337b9a，冻结，仅本地运行。沿用 P2 的 1 卡学生、2 卡分层教师、5 卡 FP32 优化器状态分片。Torch 2.8.0+cu128，Transformers 5.8.1，TRL 89c004d654083c4df565d0bb6200c5a31dcf4d60 官方分块损失。同步生成和优化由项目脚本控制，未直接启动官方单卡 Trainer。首次直接多卡加载时 HAMI 记录超出合理字节数的 OOM，故改用 CPU 载入后顺序放置。
- 按来源簇轮转、seed 42。统一 {n} 个候选训练任务，无替换，无 smoke 任务。整条 Episode 的后缀上限 {l['selected']} token，四组共用，含观察、续轮模板、所有生成与停止符，不含初始提示。依据为训练池的 39 条长度诊断，见 P2 报告，最多 {turns_str(r)}，单次输出 2,000 字符。关闭思考。微批 1，梯度累积 2，末批允许 1。按全批有效 token 归一。AdamW 恒定 LR 2e-6、betas 0.9/0.999、eps 1e-8、零衰减、梯度裁剪 1。
- B0 校验原始权重并先做开发集首题，其余放入统一评测。B1 在同序候选上按每 2 题独立生成并落盘，教师贪心，与学生状态无关。实际执行成功并通过官方 grader 的示范才进入离线缓存，重新读取后按 assistant 标签做一次 CE。学生更新不影响下一块示范。单独报告成功筛选、实际曝光和尾批。B1 不采用 OPD。
- A1 和 A2 各从相同原始权重开始，学生采样 T=1、top_p=1、top_k=0。每个任务按 seed 42 加候选偏移。每次更新后直接使用当前 BF16 权重产生下一批。教师看相同 ID 和工具反馈。均运行完整轨迹，A1 仅监督首轮，A2 监督所有学生轮。保留所有轨迹，正常情况下分别 {n//2} 步。环境故障不作训练目标，记录并保留失败。评测不挑选最佳点。
- 训练结束后统一贪心评测每组开发 38 题和测试 85 题，共 {eval_count} 份结果，每题一次。B0 首题不重复。模型无效保留在分母，故障单列。统计按 P1 口径。不能据此推出多种子显著性。
- 首个更新、此后每 {max(2,n//8)} 个更新及各组末尾原子替换本组最新的恢复点，保存 FP32 模型主副本、AdamW、调度、RNG、进度及配置。各组保留最终推理权重。恢复时校验同一冻结计划。异常保留已落盘进度，不自动切换模型或算法。仅当 HAMI 同时报告负占用或无符号下溢且预算充足，每个训练组允许一次新进程恢复。未提交的训练记录先归档，同一任务顺序从最近恢复点继续。其他异常和评测异常退出不自动重启。

三组训练和评测分别使用独立进程以隔离显存生命周期。每组首个真实更新验证所有主要层组的 FP32 变化，BF16 另行计数。B1 至少一次 Python 成功执行且答案通过才用于 SFT。每组末尾复核教师参数哈希。评测从相应终态主权重重建 BF16，并与训练结束时权重哈希核对。训练成本按操作记录参与设备，另以八卡计费上界控制预算。
    
## 压力估算

采用首次短测 P90、分层长度诊断均值和时长下限三者中较大值取得学生 S={S:.2f}、教师 T={T:.2f}。单题训练预算 1.45 × (T + 2S + 两组平摊 OPD 更新 + SFT 平摊更新 + 4 秒)，即 {train_per:.2f} 秒。独立评测按不低于 35 秒、1.8 倍首次贪心耗时、1.5 倍分层贪心均值、分层贪心均值加两倍均值标准误中的最大者，即 {E:.2f} 秒/题。贪心现有 18 题独立计时，采样速度单列。标准误仅作预算余量参考。保存按最多 15 次和额外导出时间预留。训练题数按 40 小时预警前可用时长反推，向下对齐到 8。

| 项目 | 小时 |
|---|---:|
| 启动与切换 | {setup/3600:.3f} |
| 三组训练与 B1 演示 | {n*train_per/3600:.3f} |
| 统一评测 | {eval_s/3600:.3f} |
| 检查点和导出 | {save_s/3600:.3f} |
| 独立缓冲 | {reserve/3600:.3f} |
| 未来合计 | {total/3600:.3f} |
| 距 40 小时预警 | {available/3600:.3f} |

自首次 SSH 至测算约 {(40-available/3600):.2f} 小时，计入未来预算后合计约 {(40-available/3600+total/3600):.2f} 小时。B0 初始化开发题包含在评测总数。B1 训练与示范压力估计 {n*1.45*(T+V/2+2)/3600:.2f} 小时，A1、A2 各 {n*1.45*(S+U/2+1)/3600:.2f} 小时。B1 实际步数为通过筛选数除以二向上取整。
    
未来保守估计 {total*8/3600:.2f} 逻辑 GPU-hours。40 小时预警、48 小时硬停止，硬截止从首次 SSH 起连续算，包含前期和暂停。训练期间监测实耗，无法保护评测时保存后停止并报告未完成。后台退出和阶段状态见 runs/p3/watchdog.json、runs/p3/state.json 及 runtime_budget.json。"""
    (R/'reports/FORMAL_EXPERIMENT_PLAN.md').write_text(report)
    print('plan',n,plan['seconds'],fits,total/3600)
def turns_str(r):
    return f"{r['turns']} 个助手轮、9 次 Python 执行"
if __name__=='__main__':main()
