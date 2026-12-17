"""Final release guard, combined cost ledger and Chinese 5-way summary."""
from r2base import *
T=D/'t0'
from r2analysis import _comparison,score
def quality():
    verify()
    lock=read(D/'final_lock.json');n=lock['n']
    assert n in (704,720) and common()==lock and read(D/'watchdog.json')['state']=='completed'
    assert read(D/'analysis/training.json')['n']==read(D/'results.json')['n']==n
    assert sha('runtime_budget.json')==P['prior_budget_sha']
    S=sha(T/'plan.json');p=read(T/'plan.json')
    assert p['parent_plan']==H and S==(T/'plan.sha256').read_text().strip()
    for name,h in p['files'].items():assert sha(D/name)==h
    done=read(T/'done.json')
    assert done['test']==85 and done['dev'] in (0,38) and done['weight_hash']==p1['teacher_hash'] and done['supplement']==S
    assert all(r['before']==r['after']==p1['teacher_hash'] for r in done['checks'])
    assert len(done['checks'])==2
    assert read(T/'watchdog.json')['status']=='completed'
    audit={};times={};n1=0
    for g in ['T0']+GROUPS:
        costs=[];seen=set()
        for split in ['test','dev']:
            if g=='T0' and not done[split]:continue
            path=(T if g=='T0' else D)/'eval'/(g+'_'+split+'.jsonl')
            rows=lines(path)
            assert [r['task_id'] for r in rows]==p1['eval_ids'][split]
            assert len(rows)==len(set(r['task_id'] for r in rows))
            if g=='T0':assert sha(path)==done['input_sha256'][path.name]
            for i,r in enumerate(rows):
                assert (g,r['task_id']) not in seen;seen.add((g,r['task_id']))
                assert r['ordinal']==i and r['group']==g and r['plan']==H and r['split']==split
                if g=='T0':
                    assert r['weight_hash']==p1['teacher_hash'] and r['supplement']==S
                    assert read(T/'rows'/split/('%03d.json'%i))==r
                    claim=read(T/'claims'/split/('%03d.json'%i))
                    assert claim['task']==r['task_id'] and r['replica']==claim['replica']
                else:assert r['weight_hash']==lock['hashes'][g]
                st=r['stats']
                assert st['seed']==42 and not st['sample'] and st['turns']<=10 and st['python_calls']<=9
                assert len(r['input_ids'])-st['prompt_tokens']<=4096
                costs.append(st['wall_seconds']);n1+=1
            audit[g+'_'+split]=dict(positions=len(rows),sha256=sha(path),env=sum(r['stats']['env_failure'] for r in rows))
        times[g]=dict(count=len(costs),wall_sum=sum(costs),mean=statistics.mean(costs))
    assert n1==577+done['dev']
    assert all(read(D/'control'/('verified_'+g+'.json'))['bf16']==lock['hashes'][g] for g in A)
    assert read(D/'control/verified_originals.json')['plan']==H
    return dict(plan=H,supplement=S,n=n,positions=n1,panels=audit,per_model=times,test_tasks=85,verified=True)
def measure():
    b=read(D/'runtime_budget.json')
    t=now();assert t<=end
    t0=read(T/'budget.json')
    phases=lines(T/'logs/progress.jsonl')
    # Explicit time intervals per replica include model load, waits, verification and inference.
    done=read(T/'done.json')
    timings=done['checks'];device_s=[0.]*8
    for first,w in zip([1,6],timings):
        for dev in (first,first+1):device_s[dev]+=w['at']-w['start']
    raw=read(D/'control/probe_result.json')
    assert all(abs(w['at']-w['start'])<end-origin['start'] for w in timings)
    base=b['work_gpu_h_including_probe']
    total=base+sum(device_s)/3600
    costs=dict(asof_utc=iso(t),asof_bj=iso(t,8),deadline_bj=iso(end,8),start_bj=iso(origin['start'],8),
       elapsed_h=(t-origin['start'])/3600,remaining_h=(end-t)/3600,reserved_upper_h=(t-origin['start'])*8/3600,
       reserved_limit_h=280,base_device_h_including_original_probe=base,teacher_including_load_probe_and_verification_h=sum(device_s)/3600,
       device_h_by_model_role=total,teacher_device_seconds=device_s,
       student_controller_end_bj=iso(b['watch_jobs'][-1]['end'],8),t0_end_bj=iso(done['end'],8),
       probe_baseline=raw['serial']['seconds'],probe_parallel=done['probes']['seconds'],
       test_parallel_effective=done['test_effective_parallelism'],paid_api_usd=0,lease_extension_s=0)
    assert costs['reserved_upper_h']<=280 and total<=costs['reserved_upper_h']+.01
    atomic(T/'analysis/combined_budget.json',costs)
    return costs
def join(info,cost):
    r=read(D/'results.json');t=read(D/'analysis/training.json')
    test=r['R2']['test'];cross=r['cross_round']['test'];n=info['n']
    teacher=read(T/'analysis/results.json')['test']['five']
    guard=read(T/'done.json')
    def fmt(p):
        return '—' if p is None else f"{p:+.2f}"
    def interval(q):
        return '—' if q['ci95_pp'] is None else ' 至 '.join(fmt(x) for x in q['ci95_pp'])
    text=['# DataAgent-OPD　第二轮五模型正式评测','',
        f'三组分别从 R1 的 64 题末态续训至共同 **{n} 道不同候选题**，实际新增 **{n-64} 题**。四组学生各完成 38 道开发题和 85 道测试题。冻结教师独立完成 85 道测试题及 {guard["dev"]} 道开发题。正式评测共 {info["positions"]} 个位置。未把探针、训练示范或新来源诊断题并入正式结果。','',
        '## 主要结果','',
        f'保留四组学生共同有效分母 {test["common_n"]} 题。教师与学生的同题比较另用五组共同有效的 {teacher["common_n"]} 题，覆盖 {teacher["clusters"]} 个来源簇。全量保守口径将环境故障暂计为未成功。','',
        '| 组别 | 四组共同有效 | 五组共同有效 | 各自有效 | 全 85 题保守 | 环境故障 | 模型未成功 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for g in ['T0']+GROUPS:
        v=teacher['groups'][g];q=score(test['groups'][g]['common']) if g in GROUPS else '不参与'
        text.append(f"| {g} | {q} | {score(v['common'])} | {score(v['valid'])} | {score(v['conservative'])} | {v['faults']} | {v['valid']['n']-v['valid']['ok']} |")
    text+=['','原四组共同有效测试集上，'+_comparison('A2 相对 B1',test['pairs']['A2-B1']),
           '',_comparison('A2 相对 A1',test['pairs']['A2-A1']),'',
           f"R1 和 R2 共八组在 {cross['common_n']} 题上环境均有效。"+_comparison('扩量后的 A2 相对 R1',cross['pairs']['R2_A2-R1_A2']),'',
           '## 五组严格同题的胜负与差距','',
           '| 左侧减右侧 | 改善 | 退化 | 同成 | 同败 | 净差（百分点） | 来源簇配对 95% 区间 |','|---|---:|---:|---:|---:|---:|---|']
    for name in ['A2-B0','A2-B1','A2-A1','A2-T0','B1-T0','A1-T0']:
        q=teacher['pairs'][name]
        text.append(f"| {name} | {q['improved']} | {q['regressed']} | {q['both_success']} | {q['both_fail']} | {fmt(q['delta_pp'])} | {interval(q)} |")
    text+=['','下表以原始学生 B0 为起点。剩余差距为教师成功率减学生成功率。差距弥合率用学生相对 B0 的提升除以 T0 相对 B0 的提升，不对结果截断。分母不稳定时不报告。','',
        '| 学生 | 相对 B0 提升（百分点） | 剩余差距（百分点） | 差距弥合率 |','|---|---:|---:|---:|']
    for g in A:
        u=teacher['distillation']['students'][g];v=u['gap_closure'];rate='不报告' if v is None else f'{v:.1%}'
        text.append(f"| {g} | {fmt(u['gain_pp'])} | {fmt(u['remaining_pp'])} | {rate} |")
    text+=['','## 训练、行为与解释边界','',
        '| 组别 | 有效轨迹 新增 / 累计 | 更新 新增 / 累计 | 监督 token 新增 / 累计 | R2 新增加权平均 loss |','|---|---:|---:|---:|---:|']
    for g in A:
        m=t['groups'][g]
        text.append('| '+g+' | '+' | '.join(f"{m['added'][k]:,} / {m['cumulative'][k]:,}" for k in ('exposures','steps','loss_tokens'))+f" | {m['added']['mean_token_loss']:.5f} |")
    b=test['groups']['A2']['behavior'];u=test['groups']['A2']['exhausted']
    text+=['',f"R1 的 A2 轮次耗尽为 36/81（44.4%），本轮为 {b['turn_limit']}/{b['n']}（{b['turn_rate']:.1%}）。分母均为各轮 A2 自己环境有效的测试轨迹。在本轮耗尽轨迹中，{u['repeat_code']} 条重复代码、{u['repeat_error']} 条出现重复错误、{u['no_answer']} 条未给出答案。行为可重叠，不能仅凭这些计数判定因果。详见 [逐轮证据与反例](TRAJECTORY_ANALYSIS.md)。",
        '',f"本轮 A2 与 A1 新增监督 token 之比为 {t['comparison']['added']['ratio']:.2f}。B1 按判分和成功执行过滤，三组虽然同题，却有不同的有效轨迹、监督量、更新次数、计算量和访问状态。每步 loss 按监督量聚合，不能直接恢复逐轮 KL。参见 [全程曲线](../analysis/Training_{n}.html) 和 [训练审计](TRAINING_AUDIT.md)。",
        '','单一训练种子的结果不能推断跨种子稳定性。统计区间来自 seed 42 下对来源簇的 5,000 次配对重采样。原测试集属于复测。R2 对通用数值依赖的预载修复也可能改变跨轮表现。9B 教师训练候选的 68.3% 只用于描述训练示范质量，正式结果来自本轮独立贪心交互。新来源诊断另列在 [四组详细复测](RESULTS.md)。',
        '','## 时间和交付','',
        f"从 {cost['start_bj']} 到 {cost['asof_bj']} 用时 {cost['elapsed_h']:.3f} 小时，离硬截止 {cost['deadline_bj']} 还剩 {cost['remaining_h']:.3f} 小时。统计截止到生成报告，另需压缩与本地传输。八卡预留上界 {cost['reserved_upper_h']:.2f} GPU·h，按设备角色时间合计 {cost['device_h_by_model_role']:.2f} GPU·h，其中 T0 副本含加载、探针和核验为 {cost['teacher_including_load_probe_and_verification_h']:.2f} GPU·h。设备时间包含等待，不能等同于内核活跃时间。付费 API 费用为零。", '',
        f"学生按顺序使用逻辑卡 0，教师在训练结束后使用 1–2 与 6–7。排除在正式任务外的一致性探针耗时 {cost['probe_parallel']:.1f} 秒，串行参照 {cost['probe_baseline']:.1f} 秒。教师测试实际并行系数 {cost['test_parallel_effective']:.2f}。各模型的单题时间包含工具与调度开销，参数量压缩不能直接视为吞吐量增益。",'',
        '详见 [教师对照、行为与失败分布](FIVE_MODELS.md)、[学生执行与模型路径](STUDENT_REPORT.md)、[面试技术总结](INTERVIEW.md)、[复现说明](REPRODUCE.md)。','',
        f'原始 R2 计划 SHA-256 为 {H}。新增教师评测补充计划 SHA-256 为 {info["supplement"]}。冻结教师命名参数 SHA-256 为 {p1["teacher_hash"]}。']
    a1=read(D/'analysis/A1_failure_audit.json')
    assert a1['plan']==H and a1['lock']==sha(D/'final_lock.json')
    notes=['### 首轮 OPD 的失败集中在哪里','',
        f"在两轮 A1 自身共同有效的 {len(a1['common_ids'])} 道题中，{len(a1['lost'])} 题退化、{len(a1['improved'])} 题改善。退化题中有 {a1['lost_stats']['same_observation_no_answer']} 题在成功执行相同代码并得到相同反馈后仍未回答。这个交集只用于分析原因，八组交集仍是跨轮主口径。详见 [A1 退化审计](A1_FAILURE.md)。",'']
    diag=r['R2'].get('diagnostic')
    if diag:
        notes+=['### 额外新来源诊断','',
            f"训练前另留的来源簇中，本轮按时间预选了 {diag['assigned']} 题。四组共同有效 {diag['common_n']} 题。"+'、'.join(g+' '+score(diag['groups'][g]['common']) for g in GROUPS)+'。这些来自训练来源的标签未经独立复算，结果只作探索，未合并到 85 道测试题。','']
    else:
        notes+=['### 额外新来源诊断','',r['diagnostic_status'],'']
    split=text.index('## 时间和交付')
    text[split:split]=notes
    target=D/'reports/FINAL_REPORT.md'
    saved=D/'reports/STUDENT_REPORT.md'
    if not saved.exists():shutil.copyfile(target,saved)
    target.write_text('\n'.join(text)+'\n')
    links=[('主报告','reports/FINAL_REPORT.md'),('五组同题与蒸馏效果','reports/FIVE_MODELS.md'),
           ('四组与 R1 复测','reports/RESULTS.md'),('训练曲线',f'analysis/Training_{n}.html'),
           ('训练与成本','reports/TRAINING_AUDIT.md'),('技术面试总结','reports/INTERVIEW.md'),
           ('轨迹证据','reports/TRAJECTORY_ANALYSIS.md'),('A1 退化审计','reports/A1_FAILURE.md'),
           ('环境故障','reports/INFRA_AUDIT.md'),('模型权重位置','reports/STUDENT_REPORT.md'),
           ('复现说明','reports/REPRODUCE.md'),('五组逐题记录','t0/analysis/details.jsonl'),
           ('教师计划','t0/plan.json'),('原冻结计划','plan.json')]
    assert all((D/f).is_file() for _,f in links)
    idx=['# DataAgent-OPD 第二轮交付','',f'运行 {D.name}。共同 {n} 题，新增 {n-64} 题。五组共完成 {info["positions"]} 个正式评测位置。','']
    idx+=['- ['+name+']('+str(D.relative_to(ROOT))+'/'+f+')' for name,f in links]
    idx+=['','解压后打开链接。SHA256SUMS.txt 用于逐文件校验。项目根目录的 reports 是 R1 材料，R2 报告位于上述运行目录。训练和推理所需的大权重保留在服务器。']
    (D/'analysis/INDEX.md').write_text('\n'.join(idx)+'\n')
    repro=D/'reports/REPRODUCE.md'
    if 'teacherwatch.py' not in repro.read_text():
        with repro.open('a') as f:
            f.write("""
## 增补教师评测

相同项目根、数据和所有模型文件保持可用时，在新实验中先执行 supplement.py 冻结独立协议，再用原项目 Python 运行 teacherwatch.py。只在训练结束并锁权后，守护程序才会调用 teacher.py run。每个任务均有独占认领文件。旧目录禁止复跑。设备与时间证据在 t0 目录。原四组计划和代码的哈希仍按 plan.json 校验。

已有全部原始轨迹时，CPU 复核命令如下。

    .runtime/bin/python -B "$D/scripts/five.py"
    .runtime/bin/python -B "$D/scripts/rounds.py"
    .runtime/bin/python -B "$D/scripts/curves.py" server

对外轻量包只含统计明细和脱敏轨迹证据。服务器保留 T0 原始评测记录 t0/eval、逐题认领及学生 eval 和 train 的原始轨迹。学习率、工具、数据来源、角色掩码和模型哈希见两份方案与审计表。
""")
def finish():
    while not (T/'done.json').exists() or read(T/'watchdog.json',{}).get('status')!='completed':
        if now()>end-360:raise TimeoutError('T0 delivery check failed')
        time.sleep(12)
    check=quality()
    for script in [['five.py'],['rounds.py'],['curves.py','server']]:
        run=[PY,'-B',str(D/'scripts'/script[0])]+script[1:]
        subprocess.run(run,env=env(),check=True,timeout=max(2,end-now()-120))
    costs=measure()
    join(check,costs)
    for name in ['FINAL_REPORT.md','STUDENT_REPORT.md','INTERVIEW.md','FIVE_MODELS.md','REPRODUCE.md','TRAJECTORY_ANALYSIS.md','TRAINING_AUDIT.md']:
        assert (D/'reports'/name).stat().st_size>400,name
    check.update(report_at=iso(now(),8),scripts={p.name:sha(p) for p in (D/'scripts').glob('*.py')})
    atomic(T/'complete.json',check)
    print('five-way verified',check['positions'],check['n'])
