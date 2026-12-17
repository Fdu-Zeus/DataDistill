"""训练侧只读复核。生产入口在 R1 项目根运行，完全依据 R2 最终锁定点取数。

不加载权重、不依赖 GPU、不解码评测题，输出只含训练标识、计数和散列。
"""
from collections import Counter
from statistics import median
import csv
import hashlib
import io
import json
import math
import os
import re

GROUPS = ('B1','A1','A2')
SECTIONS = ('r1','added','cumulative')
LABELS = dict(r1='R1 原始',added='R2 本轮',cumulative='锁定累计')
LAYERS = {str(n) for n in range(24)} | {'model.embed_tokens.weight','model.norm.weight'}


def require(ok, msg):
    if not ok:
        raise ValueError('训练审计失败 '+msg)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def ratio(a, b):
    return a / b if b else None


def display(x, dec=2):
    return '—' if x is None else f'{x:.{dec}f}'


def frac(x, n):
    return f'{x}/{n}（{100*x/n:.1f}%）' if n else '0/0（无样本）'


def fmt(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(',',':'))


def store(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    with tmp.open('w', encoding='utf-8', newline='') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def csv_text(rows):
    text = io.StringIO(newline='')
    keys = list(dict.fromkeys(k for row in rows for k in row))
    writer = csv.DictWriter(text, fieldnames=keys, lineterminator='\n')
    writer.writeheader()
    for row in rows:
        values = {}
        for k,v in row.items():
            if isinstance(v,(dict,list,tuple)):
                v = fmt(v)
            if isinstance(v,str) and v.startswith(('=','+','-','@','\t','\r')):
                v = "'"+v
            values[k] = v
        writer.writerow(values)
    return text.getvalue()


def sequence(g, row, name):
    """由事件独立重建每个助手输出段及其前一位置的预测掩码。区间右端不含。"""
    s, trace, tokens, roles = row['stats'],row['trace'],row['input_ids'],row['roles']
    prompt, failed = s['prompt_tokens'],s['env_failure']
    require(0<prompt<=len(tokens)==len(roles)<=prompt+4096 and
            all(type(t) is int and t>=0 for t in tokens),name+' 序列长度或 token')
    require(len(trace)==s['turns']<=10 and (failed or len(trace)>0),name+' 轮数')
    reconstructed = [0]*len(tokens)
    position, prefix_tokens = prompt, 0
    ranges, calls, seen_code, seen_err = [],[],set(),set()
    repeated = repeated_err = short = pyerrors = eos = dropped = 0
    first_error, corrected = None, False
    for k,ev in enumerate(trace,1):
        a,b = ev['start'],ev['end']
        position_end = ev.get('context_end',b)
        require(k==ev['turn'] and position==a<b<=position_end<=len(tokens),name+' 助手与观察区间')
        require(k==len(trace) or position_end>b,name+' 多轮间缺少工具上下文')
        reconstructed[a:b]=[k]*(b-a)
        prefix_tokens += a
        position = position_end
        if k==1 or g!='A1':
            ranges.append([a,b])
        if ev['eos'] is not None:
            require(tokens[b-1]==ev['eos'] in (248044,248046),name+' 停止符')
            eos += 1
        dropped += ev.get('dropped_observation_tokens',0)
        for call in ev['calls']:
            if 'rc' not in call:
                continue
            require(call['name']=='run_python',name+' 未知工具执行')
            code = (call.get('argument') or '').strip().replace('\r\n','\n')
            repeated += int(code in seen_code)
            short += int(len(code)<=80)
            seen_code.add(code)
            calls.append(call['rc'])
            if call['rc']:
                first_error = first_error or k
                pyerrors += 1
                msg = (call.get('output') or '').strip().splitlines()
                if msg:
                    repeated_err += int(msg[-1] in seen_err)
                    seen_err.add(msg[-1])
            elif first_error is not None and first_error<k:
                corrected = True
    require(position==len(tokens) and reconstructed==roles,name+' 角色向量与事件不一致')
    first, generated = roles.count(1), len(tokens)-roles.count(0)
    obs = len(tokens)-prompt-generated
    require(s['first_turn_tokens']==first and s['generated_tokens']==generated and
            s['observation_tokens']==obs and s['input_tokens']==prefix_tokens and
            s['total_tokens']==prefix_tokens+generated,name+' 统计 token 数')
    require(0<=pyerrors==s['python_errors']<=s['python_calls']<=9,name+' 执行计数')
    require(len(calls)<=s['python_calls'] and (failed or len(calls)==s['python_calls']),name+' 工具返回')
    require(failed or bool(s['corrected'])==corrected,name+' 错误恢复计数')
    stop = s['stop_reason']
    require(bool(s['turn_limit'])==(stop=='turn_limit') and
            bool(s['token_limit'])==(stop=='token_limit'),name+' 耗尽标记')
    supervised = sum(b-a for a,b in ranges)
    require(supervised==(first if g=='A1' else generated),name+' 监督位置数')
    return dict(sequence_tokens=len(tokens),prompt_tokens=prompt,generated_tokens=generated,
                observation_tokens=obs,input_tokens=prefix_tokens,total_tokens=s['total_tokens'],
                first_turn_tokens=first,later_tokens=generated-first,mask_tokens=supervised,
                target_ranges=ranges,logit_ranges=[[a-1,b-1] for a,b in ranges],
                eos_tokens=eos,dropped_observation_tokens=dropped,
                python_returns=len(calls),successful_python=len(calls)-pyerrors,
                repeated_python=repeated,repeated_error=repeated_err,short_python=short,
                later_correction=corrected,at_turn_cap=s['turns']==10,
                suffix_full=len(tokens)==prompt+4096,
                at_both_caps=s['turns']==10 and len(tokens)==prompt+4096,
                token_stop_at_turn_cap=s['turns']==10 and bool(s['token_limit']),
                has_output_no_submit=bool(len(calls)>pyerrors and not s['submitted']),
                trajectory_sha256=sha(fmt([tokens,roles,trace]).encode()))


def one_row(base,g,phase,i,r,task,record,plan,token):
    name=f'{phase}/{g}/{i}'
    s = r['stats']
    teacher = g=='B1'
    require(r['index']==i and r['group']==g and r['plan']==plan and r['task_id']==task,
            name+' 序号、组别、计划或题目')
    require(r['cluster']==record['cluster'] and r['source']==record['source'] and
            record['split']=='train',name+' 来源')
    require(s['seed']==42+i and s['sample']==(not teacher),name+' 解码策略或种子')
    if teacher:
        require(isinstance(r['success'],bool) and r['policy_step'] is None,name+' 教师演示')
    elif not s['env_failure']:
        require(r['success'] is None and r['grade_method']=='not_scored',name+' OPD 轨迹被判分')
    valid,reason = bool(base.eligible(g,r)),base.exclusion(g,r)
    if phase=='R2':
        base.checkrow(g,r,i)
        require(r['eligible']==valid and r['exclusion']==reason,name+' 过滤条件')
    info = sequence(g,r,name)
    require(not valid or info['mask_tokens']>0,name+' 空监督')
    for k in ('wall_seconds','generation_seconds','tool_seconds','cpu_seconds','startup_seconds'):
        v=s.get(k)
        require((v is None and k in ('cpu_seconds','startup_seconds')) or
                (isinstance(v,(float,int)) and math.isfinite(v) and v>=0),name+' 成本异常 '+k)
    fields = ('seed','turns','tool_calls','invalid_tool_calls','python_calls','python_errors',
              'turn_limit','token_limit','submitted','answered','invalid_output','env_failure','timeout',
              'stop_reason','generation_seconds','wall_seconds','tool_seconds','cpu_seconds','startup_seconds')
    out = dict(phase=phase,group=g,index=i,ordinal=i+1,task_id=task,source=r['source'],cluster=r['cluster'],
               difficulty=record['difficulty'],plan=plan,policy_step=r['policy_step'],eligible=valid,
               exclusion=reason,error_type=s.get('error_type'),grade_method=r['grade_method'],
               teacher_correct=r['success'] if teacher else None,optimizer_step=None,
               loss_tokens=info['mask_tokens'] if valid else 0,record_sha256=token,**info)
    out.update({k:s.get(k) for k in fields})
    if not valid:
        out.update(target_ranges=[],logit_ranges=[])
    return out


def evidence(v,changed,name):
    if changed is not None:
        require(set(changed)==LAYERS,name+' FP32 更新层组异常')
    if v is None:
        return dict(verification=False,fp32_groups=len(changed or []))
    norms,delta,cast=v['gradient_norms'],v['fp32_max_delta'],v['changed_bf16_elements']
    require(v['optimizer_excludes_teacher'] and len(norms)==320 and set(delta)==set(norms)==set(cast),
            name+' 梯度或优化器参数证据缺失')
    require(all(math.isfinite(x) and x>=0 for q in (norms,delta,cast) for x in q.values()),
            name+' 非有限梯度或更新量')
    def groups(q):
        return {k.split('.')[2] if k.startswith('model.layers.') else k for k,x in q.items() if x>0}
    require(set(v['layers'])==groups(norms)==groups(delta)==LAYERS,name+' 主层未更新')
    return dict(verification=True,fp32_groups=len(changed or groups(delta)),
                bf16_groups=len(groups(cast)),bf16_elements=sum(cast.values()),
                positive_gradient_tensors=sum(x>0 for x in norms.values()))


def validate_steps(g,phase,rows,steps,start,plan):
    """只跟踪实际确认的更新。尾批不跨 R1/R2 重拼，最后更新外的档位不计入。"""
    accepted = [x for x in rows if x['eligible']]
    consumed = 0
    result = []
    for j,(step,digest) in enumerate(steps,1):
        n = start+j
        name = f'{phase}/{g}/step-{n}'
        size = step['batch']
        require(step['group']==g and step['plan']==plan and step['optimizer_step']==n
                and step['policy_step']==n-1 and size in (1,2),name+' 计划、组别或步序')
        batch=accepted[consumed:consumed+size]
        consumed+=size
        expected=[x['index'] for x in batch]
        require(len(batch)==size and step['ids']==[x['task_id'] for x in batch],name+' 跳题或重复更新')
        if phase=='R2':
            require(step['indices']==expected and step['before_step']==n-1,name+' 更新前步序或索引')
            require(not (size==1 and not step['tail']),name+' 未记录尾批')
            if j==1:
                require(step.get('fp32_changed') is not None,name+' 首批 FP32 证据缺失')
        else:
            require(step['global_step']==n and step['cursor']>expected[-1],name+' 原游标错误')
        for x in batch:
            require(x['optimizer_step'] is None and (g=='B1' or x['policy_step']==n-1),
                    name+' 策略版本不匹配')
            x['optimizer_step']=n
        totals=lambda key:sum(x[key] for x in batch)
        target=totals('loss_tokens')
        require(step['sequence_tokens']==totals('sequence_tokens') and step['loss_tokens']==target and
                step['student_generated_tokens']==(0 if g=='B1' else totals('generated_tokens')) and
                step['teacher_scoring_tokens']==(0 if g=='B1' else target) and
                step['teacher_context_tokens']==(0 if g=='B1' else totals('sequence_tokens')),
                name+' 监督或教师计数')
        require(step['learning_rate']==2e-6 and step['gradient_tensors']==320 and step['grad_norm']>0
                and step['update_seconds']>=0 and all(math.isfinite(step[k]) for k in
                ('loss','grad_norm','update_seconds')),name+' 优化器配置或非有限数值')
        extra = evidence(step.get('verification'),step.get('fp32_changed'),name)
        if phase=='R1' and j==1:
            require(extra['verification'],name+' R1 首批证据缺失')
        # 故障样本落在最后一个合格样本后时，单样本更新仍发生在整档末尾。
        cursor = step['cursor'] if phase=='R1' else (step['stage'] if size==1 else expected[-1]+1)
        result.append(dict(phase=phase,group=g,optimizer_step=n,before_step=n-1,batch=size,cursor=cursor,
            stage=step.get('stage'),tail=step.get('tail',size==1),indices=expected,ids=step['ids'],
            loss_tokens=target,loss=step['loss'],grad_norm=step['grad_norm'],
            learning_rate=step['learning_rate'],gradient_tensors=step['gradient_tensors'],
            teacher_context_tokens=step['teacher_context_tokens'],teacher_scoring_tokens=step['teacher_scoring_tokens'],
            update_seconds=step['update_seconds'],peak_mib=step['peak_mib'],reserved_mib=step['reserved_mib'],
            host_max_rss_mib=step['host_max_rss_mib'],record_sha256=digest,plan=plan,**extra))
    require(consumed==len(accepted),g+' 未消费有效样本')
    if g!='B1':
        by_cursor = {s['cursor']:s['optimizer_step'] for s in result}
        require(len(by_cursor)==len(result),g+' 重复的更新游标')
        live_step = start
        for row in rows:
            require(row['policy_step']==live_step,g+' 采样版本在两次更新之间发生漂移')
            pos = row['index']+1
            if pos in by_cursor:
                live_step += 1
                require(by_cursor[pos]==live_step,g+' 更新游标逆序')
        require(live_step==start+len(result),g+' 更新游标超出锁定前缀')
    return result


def summary(g, rows, steps):
    n = len(rows)
    valid = [r for r in rows if not r['env_failure']]
    used = [r for r in rows if r['eligible']]
    errors = [r for r in valid if r['python_errors']]
    corrected = [r for r in errors if r['later_correction']]
    graded = [r for r in valid if r['teacher_correct']]
    total=lambda k:sum(r[k] for r in rows)
    count=lambda k:sum(r[k] for r in valid)
    cost=lambda k:sum(r[k] for r in rows if r[k] is not None)
    upd=lambda k:sum(r[k] for r in steps)
    tokens=total('loss_tokens')
    require(tokens==upd('loss_tokens') and len(used)==upd('batch'),g+' 曝光或监督不一致')
    def peaks(k):
        return [max((s[k][i] for s in steps), default=None) for i in range(8)]
    return dict(
        candidates=n,rollouts=n,sources=len({r['source'] for r in rows}),
        clusters=len({r['cluster'] for r in rows}),exposures=len(used),steps=len(steps),
        single_batches=sum(s['batch']==1 for s in steps),two_batches=sum(s['batch']==2 for s in steps),
        env_failures=n-len(valid),valid=len(valid),keep_rate=ratio(len(used),n),
        exclusions=dict(Counter(r['exclusion'] for r in rows if not r['eligible'])),
        teacher_correct=len(graded) if g=='B1' else None,
        teacher_pass_rate=ratio(len(graded),len(valid)) if g=='B1' else None,
        teacher_generated_tokens=total('generated_tokens') if g=='B1' else 0,
        student_generated_tokens=total('generated_tokens') if g!='B1' else 0,
        teacher_context_tokens=upd('teacher_context_tokens'),teacher_scoring_tokens=upd('teacher_scoring_tokens'),
        loss_tokens=tokens,loss_per_candidate=ratio(tokens,n),loss_per_exposure=ratio(tokens,len(used)),
        median_loss_per_exposure=median([r['loss_tokens'] for r in used]) if used else None,
        mask_share=ratio(tokens,total('generated_tokens')),input_tokens=total('input_tokens'),
        generated_tokens=total('generated_tokens'),total_tokens=total('total_tokens'),
        valid_first_tokens=sum(r['first_turn_tokens'] for r in used),
        valid_later_tokens=sum(r['later_tokens'] for r in used),
        prompt_tokens=total('prompt_tokens'),observation_tokens=total('observation_tokens'),
        dropped_observation_tokens=total('dropped_observation_tokens'),
        mean_turns=ratio(count('turns'),len(valid)),
        median_turns=median(r['turns'] for r in valid) if valid else None,
        tool_calls=count('tool_calls'),invalid_tool_calls=count('invalid_tool_calls'),
        python_calls=count('python_calls'),python_errors=count('python_errors'),
        python_error_rate=ratio(count('python_errors'),count('python_calls')),
        repeated_python=count('repeated_python'),repeated_error=count('repeated_error'),
        short_python=count('short_python'),has_output_no_submit=count('has_output_no_submit'),
        submitted=count('submitted'),answered=count('answered'),invalid_output=count('invalid_output'),
        error_episodes=len(errors),corrected=len(corrected),correction_rate=ratio(len(corrected),len(errors)),
        recovered_correct=sum(bool(r['teacher_correct']) for r in corrected) if g=='B1' else None,
        timeout=total('timeout'),turn_limit=count('turn_limit'),token_limit=count('token_limit'),
        at_turn_cap=count('at_turn_cap'),suffix_full=count('suffix_full'),at_both_caps=count('at_both_caps'),
        token_stop_at_turn_cap=count('token_stop_at_turn_cap'),
        stop_reasons=dict(Counter(r['stop_reason'] for r in valid)),
        cpu_s=cost('cpu_seconds'),cpu_samples=sum(r['cpu_seconds'] is not None for r in rows),
        tool_seconds=cost('tool_seconds'),startup_seconds=cost('startup_seconds'),
        generation_seconds=cost('generation_seconds'),rollout_seconds=cost('wall_seconds'),
        update_seconds=upd('update_seconds'),mean_token_loss=ratio(sum(r['loss']*r['loss_tokens'] for r in steps),tokens),
        grad_norm_max=max((r['grad_norm'] for r in steps),default=None),
        peak_mib=peaks('peak_mib'),reserved_mib=peaks('reserved_mib'),
        peak_host_rss_mib=max((r['host_max_rss_mib'] for r in steps),default=None))


def raw_lines(file):
    with file.open('rb') as f:
        for raw in f:
            if raw.strip():
                yield json.loads(raw),sha(raw)


def r1(base,g,manifest):
    old = base.read(base.R1/'training.json')[g]
    rp = base.R1/(g+('_demos.jsonl' if g=='B1' else '_rollouts.jsonl'))
    sp = base.R1/f'{g}_steps.jsonl'
    require(old['plan']==base.H1 and old['group']==g and base.sha(rp)==old['episodes_sha'] and
            base.sha(sp)==old['steps_sha'],g+' R1 日志或计划变化')
    require(old['teacher_before']==old['teacher_after']==base.p1['teacher_hash'] and
            old['student_before']==base.p1['student_hash']!=old['student_after'],g+' R1 权重')
    rows=[]
    for i,(raw,h) in enumerate(raw_lines(rp)):
        task=base.p1['ids'][i]
        rows.append(one_row(base,g,'R1',i,raw,task,manifest[task],base.H1,h))
    steps=validate_steps(g,'R1',rows,raw_lines(sp),0,base.H1)
    stats=summary(g,rows,steps)
    for k in ('steps','candidates','exposures','env_failures','student_generated_tokens',
              'teacher_generated_tokens','teacher_context_tokens','teacher_scoring_tokens',
              'loss_tokens','rollout_seconds','update_seconds','cpu_s','tool_seconds'):
        require(math.isclose(stats[k],old[k],rel_tol=1e-8,abs_tol=1e-6),g+' R1 汇总漂移 '+k)
    stats.update(wall_s=old['wall_s'],gpu_hours_upper=old['gpu_hours_upper'],
                 steps_sha256=old['steps_sha'],episodes_sha256=old['episodes_sha'])
    return rows,steps,stats


def current(base,g,manifest,lock):
    ref = lock['groups'][g]
    before = base.initial(g)
    lo,n = base.P['start'],lock['n']
    require(before['cursor']==lo and ref['cursor']==n and ref['group']==g and not ref['pending'],
            g+' 起止游标或未处理尾批')
    require(ref['plan']==(base.H1 if ref.get('parent') else base.H),g+' 锁定点所属计划')
    if base.P['route']=='resume':
        require(before['plan']==base.H1 and before['group']==g and not before['pending'],g+' 父状态错误')
    rows=[]
    for i in range(lo,n):
        path=base.pathrow(g,i)
        data=path.read_bytes()
        raw=json.loads(data)
        require(raw['run']==base.D.name,g+' R2 样本运行标识')
        if g=='B1':
            require(raw==base.read(base.cache(i)),f'B1 演示缓存回放不一致 {i}')
        task=base.ids[i]
        rows.append(one_row(base,g,'R2',i,raw,task,manifest[task],base.H,sha(data)))
    def records():
        for i in range(before['step']+1,ref['step']+1):
            data=base.stepfile(g,i).read_bytes()
            step=json.loads(data)
            require(step['run']==base.D.name and step['stage'] in base.P['levels'] and
                    max(step['indices'])<step['stage']<=n, g+' 阶段或运行标识')
            if i==before['step']+1:
                expected='CE' if g=='B1' else 'KL(student||teacher)'
                frozen='verified_offline' if g=='B1' and base.P['dual'] else base.p1['teacher_hash']
                require(step['objective']==expected and step['teacher_frozen']==frozen,g+' 首批目标或教师标识')
                x,y=step['fp32_before'],step['fp32_after']
                require(len(x)==len(y)==320 and x!=y and
                        all(re.fullmatch('[0-9a-f]{64}',h) for h in x+y), g+' FP32 哈希')
            yield step,sha(data)
    steps=validate_steps(g,'R2',rows,records(),before['step'],base.H)
    require(before['consumed']+sum(r['eligible'] for r in rows)==ref['consumed'],g+' 已消费轨迹数')
    require(before['step']+len(steps)==ref['step'],g+' 优化器步数')
    # 在每一档按合格轨迹顺序配成二元批，末尾才允许单样本更新。
    stages=[s['stage'] for s in steps]
    require(stages==sorted(stages),g+' 阶段逆序')
    for s,next_s in zip(steps,steps[1:]):
        require(not s['tail'] or s['stage']!=next_s['stage'],g+' 非末尾单样本')
    return rows,steps


def group_cost(base,g,lock):
    logs=base.D/'logs'
    n=lock['n']
    done=[r for r in base.lines(logs/'group_done.jsonl') if r['group']==g]
    for r in done:
        require(r['plan']==base.H and r['teacher_after']==base.p1['teacher_hash'],g+' 教师末态或计划变化')
    within=[r for r in done if r['cursor']<=n]
    ref=lock['groups'][g]
    if ref.get('parent'):
        require(lock['hashes'][g]==base.parents[g]['bf16'],g+' 父末态推理哈希')
    else:
        matched=[r for r in within if r['cursor']==n and r['checkpoint']==ref['sha256']]
        require(matched and matched[-1]['bf16']==lock['hashes'][g] and
                matched[-1]['step']==ref['step'] and matched[-1]['consumed']==ref['consumed'],
                g+' 锁定点不匹配')
    saves=[r for r in base.lines(logs/'checkpoints.jsonl') if r['group']==g]
    restores=[r for r in base.lines(logs/'restores.jsonl') if r['group']==g]
    require(all(r['verified'] and r['linked_plan']==base.H for r in restores),g+' 恢复证据异常')
    loads=[r for r in base.lines(logs/'loads.jsonl') if r['group']==g and r['mode'] in ('train','demo')]
    teachers=base.lines(logs/'teachers.jsonl') if g=='B1' else []
    require(all(r['before']==r['after']==base.p1['teacher_hash'] for r in teachers),'教师副本哈希')
    def elapsed(v):
        return sum(x['seconds'] for x in v)
    def excess(folder,limit):
        return sum(int(p.stem)>=limit for p in folder.glob('*.json') if p.stem.isdigit())
    return dict(locked_completed_worker_s=elapsed(within),completed_worker_s=elapsed(done),
        completed_stages=[r['cursor'] for r in within],committed_checkpoints=len(saves),checkpoint_s=elapsed(saves),
        checkpoint_bytes=sum(r['bytes'] for r in saves),load_calls=len(loads),load_s=elapsed(loads),
        restores=len(restores),restore_s=elapsed(restores),teacher_workers=len(teachers),
        teacher_verified_rows=sum(r['count'] for r in teachers),
        beyond_lock_rows=excess(base.pathrow(g,0).parent,n),
        beyond_lock_steps=excess(base.stepfile(g,0).parent,ref['step']+1),
        beyond_lock_cache=excess(base.cache(0).parent,n) if g=='B1' else 0,
        archived_rows=len(list((base.pathrow(g,0).parent/'archive').glob('*'))),
        archived_steps=len(list((base.stepfile(g,0).parent/'archive').glob('*'))))


def compare(bygroup):
    """所有组按任务标识配对，即使 B1 未通过，也保留其候选行。"""
    pairs=[]
    for i,rows in enumerate(zip(*(bygroup[g] for g in GROUPS),strict=True)):
        require(all((r['index'],r['task_id'],r['seed'],r['cluster'])==
                    (i,rows[0]['task_id'],42+i,rows[0]['cluster']) for r in rows),'组间题目顺序不一致')
        pair=dict(index=i,ordinal=i+1,task_id=rows[0]['task_id'],seed=42+i,cluster=rows[0]['cluster'])
        for g,r in zip(GROUPS,rows):
            for k in ('eligible','loss_tokens','generated_tokens','turns','python_calls','python_errors','exclusion'):
                pair[g+'_'+k]=r[k]
        pair.update(all_eligible=all(r['eligible'] for r in rows),
                    opd_pair=rows[1]['eligible'] and rows[2]['eligible'],
                    loss_token_delta=rows[2]['loss_tokens']-rows[1]['loss_tokens'])
        pairs.append(pair)
    return pairs


def compare_stats(pairs):
    both=[r for r in pairs if r['opd_pair']]
    a1=sum(r['A1_loss_tokens'] for r in pairs)
    a2=sum(r['A2_loss_tokens'] for r in pairs)
    return dict(n=len(pairs),all_eligible=sum(r['all_eligible'] for r in pairs),
                paired_valid=len(both),a1_loss_tokens=a1,a2_loss_tokens=a2,ratio=ratio(a2,a1),
                paired_token_ratio=ratio(sum(r['A2_loss_tokens'] for r in both),
                                         sum(r['A1_loss_tokens'] for r in both)),
                paired_median_delta=median(r['loss_token_delta'] for r in both) if both else None)


def timing(base,n):
    """按控制器进程区间计费，演示双副本共用一个区间。切换和重试保留。"""
    marks=base.lines(base.D/'logs/progress.jsonl')
    # The compatibility handoff occurred after the two final teacher hashes,
    # before the next 6-second poll could emit a zero-device transition.
    jobs=base.read(base.D/'runtime_budget.json')['watch_jobs']
    evidence=base.lines(base.D/'logs/teachers.jsonl')
    for job in jobs:
        if job.get('stop_reason')!='SIGTERM' or job['plan']!=base.H:
            continue
        seq=[m for m in marks if job['start']<=m['at']<=job['end']]
        if not seq or seq[-1]['phase']!='dual' or not seq[-1]['devices']:
            continue
        last=seq[-1]
        done=[v for v in evidence if job['start']<=v['end']<=job['end'] and v['n']==last['target']]
        require({v['first'] for v in done}=={1,6} and sum(v['count'] for v in done)==last['stage_candidates']
                and all(v['before']==v['after']==base.p1['teacher_hash'] for v in done),'教师阶段交接时长无完整证据')
        marks.append(dict(group='B1',phase='dual',at=job['end'],devices=[],code=0,source='verified_teacher_handoff'))
    marks.sort(key=lambda v:v['at'])
    windows=[]
    active={}
    last=None
    for p in marks:
        g,phase,t=p['group'],p['phase'],p['at']
        if last is not None and last['group'] in active:
            w=active[last['group']]
            for device in set(last.get('devices',[])):
                w['device_s'][device]+=max(0,t-last['at'])
        last=p
        if g not in GROUPS:
            continue
        if phase in ('start_train','start_dual'):
            if g in active:
                windows.append(active.pop(g))
            active[g]=dict(group=g,mode=phase[6:],target=p['target'],start=t,wall_s=None,
                           device_s=[0.]*8,kept_stage=p['target']<=n,code=None)
        elif g in active:
            w=active[g]
            if (w['mode']=='train' and phase=='exit_train') or (
                    w['mode']=='dual' and phase=='dual' and not p['devices']):
                w.update(end=t,wall_s=max(0,t-w['start']),code=p.get('code'))
                windows.append(active.pop(g))
    windows.extend(active.values())
    def subset(items):
        complete=[x for x in items if x['wall_s'] is not None]
        devices=[sum(w['device_s'][k] for w in complete) for k in range(8)]
        wall=sum(w['wall_s'] for w in complete)
        return dict(wall_s=wall,gpu_hours_upper=8*wall/3600,device_seconds=devices,
                    role_gpu_h=sum(devices)/3600,incomplete_windows=len(items)-len(complete),
                    failed_windows=sum(w['code'] not in (0,None) for w in complete),
                    dual_wall_s=sum(w['wall_s'] for w in complete if w['mode']=='dual'))
    return dict(windows=windows,**{g:dict(
        kept=subset([x for x in windows if x['group']==g and x['kept_stage']]),
        extra=subset([x for x in windows if x['group']==g and not x['kept_stage']])) for g in GROUPS})


def audit(base):
    base.verify()
    d, p, start = base.D,base.P,base.P['start']
    resumed = p['route']=='resume'
    lock=base.read(d/'final_lock.json')
    n=lock['n']
    require(start==(64 if resumed else 0) and n>start and n in p['levels'] and
            lock==base.common() and lock['plan']==base.H,'最终共同档位或配置')
    require(lock['hashes']['B0']==base.p1['student_hash'] and len(base.ids)>=n,'基线权重或候选不足')
    manifest=base.read(base.ROOT/'manifests/data_manifest.json')['tasks']
    data=base.read(d/'manifests/r2_data_audit.json')
    for key,value in data['output_sha256'].items():
        require(base.sha(d/'manifests'/key)==value,'冻结数据变化 '+key)
    require([v['task_id'] for v in data['candidate_records']]==base.ids and
            all(v['index']==i and v['seed']==42+i and v['cluster']==manifest[base.ids[i]]['cluster']
                for i,v in enumerate(data['candidate_records'])),'冻结任务或种子不符')
    require(not any(any(v.values()) for v in data['overlap'].values()),'隔离审计异常')
    times=timing(base,n)
    result=dict(run=d.name,route=p['route'],n=n,start=start,parent_run=base.OLD,parent_plan=base.H1,
                plan=base.H,lock_sha256=base.sha(d/'final_lock.json'),
                candidate_sha256=base.sha(d/'manifests/candidates.json'),
                r2_data_sha256=base.sha(d/'manifests/r2_data_audit.json'),
                new_distinct_ids=len(set(base.ids[:n])-set(base.p1['ids'])),
                groups={},timing=times,hashes=lock['hashes'])
    all_rows=[]
    all_steps=[]
    final={}
    panels=[]
    for g in GROUPS:
        old_rows,old_steps,prior=r1(base,g,manifest)
        rows,steps=current(base,g,manifest,lock)
        if resumed:
            entry=base.initial(g)
            require(entry['step']==len(old_steps) and entry['consumed']==prior['exposures']
                    and entry['sha256']==base.parents[g]['sha256'],g+' 父恢复点计数')
        new=summary(g,rows,steps)
        final[g]=(old_rows+rows) if resumed else rows
        combined=summary(g,final[g],(old_steps+steps) if resumed else steps)
        ref=lock['groups'][g]
        require(combined['steps']==ref['step'] and combined['exposures']==ref['consumed']
                and combined['candidates']==n,g+' 锁定计数不符')
        cost=group_cost(base,g,lock)
        for k in ('wall_s','gpu_hours_upper'):
            new[k]=times[g]['kept'][k]
            combined[k]=new[k]+(prior[k] if resumed else 0)
        result['groups'][g]=dict(r1=prior,added=new,cumulative=combined,
            checkpoint_sha256=ref['sha256'],final_student=lock['hashes'][g],
            parent_sha256=base.initial(g).get('sha256'),execution=cost,
            first_r2_update=steps[0] if steps else None)
        for section in SECTIONS:
            panels.append(dict(group=g,section=section,**result['groups'][g][section]))
        all_rows+=old_rows+rows
        all_steps+=old_steps+steps
    paired=compare(final)
    result['comparison']={'cumulative':compare_stats(paired),'added':compare_stats(paired[start:])}
    result['shared_candidates_sha256']=sha(fmt([r['task_id'] for r in paired]).encode())
    dest=d/'analysis'
    outputs={}
    for key,records in [('tasks',all_rows),('steps',all_steps),('summary',panels),
                        ('paired',paired),('windows',times['windows'])]:
        file=dest/f'train_{key}.csv'
        store(file,csv_text(records))
        outputs[str(file.relative_to(d))]=base.sha(file)
    result['csv_sha256']=outputs
    store(d/'reports/TRAINING_AUDIT.md',report(result))
    base.atomic(dest/'training.json',result)
    return result


def report(m):
    resumed=m['route']=='resume'
    way='64 题后按各组自己的 R1 末态继续扩训' if resumed else '三组从原始学生统一重训'
    n=m['n']
    block=['# R2 训练审计','',
           f"锁定共同候选 **{n} 题**，相对历史 64 题有 **{m['new_distinct_ids']} 个新 ID**。"
           f"三组采用{way}。按相同顺序逐题对齐，未给失败候选补题。"
           'B0 仅参与评测。','',
           '本轮口径只看 R2 实际处理的锁定前缀。'+(
           '历史尾批已经提交，未在 R2 开头补齐。阶段末尾也可提交单样本，不能把结果等同于一次不中断的全程更新。'
           if resumed else '重训结果的累计统计只包含本轮，未叠加历史曝光或历史优化器步。'),
           '',
           '## 使用的轨迹与真实更新','',
           '| 组 | 口径 | 候选 | 簇 | 曝光 / 候选 | 更新 | 单样本步 | 学生生成 | 教师生成 | 教师评分 | 教师上下文 | 监督 token |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    def panels():
        for g in GROUPS:
            for key in SECTIONS:
                yield g,LABELS[key],m['groups'][g][key]
    for g,label,x in panels():
        block.append(f"| {g} | {label} | {x['candidates']} | {x['clusters']} | {frac(x['exposures'],x['candidates'])} | {x['steps']} | {x['single_batches']} | {x['student_generated_tokens']} | {x['teacher_generated_tokens']} | {x['teacher_scoring_tokens']} | {x['teacher_context_tokens']} | {x['loss_tokens']} |")
    block+=['','生成量含未通过和基础设施故障前已生成的 token。教师评分量只计蒸馏分布实际计算的位置，教师上下文量计送入模型的完整无填充序列。B1 的 CE 标签来自离线演示，教师不对 CE 做概率评分。',
            '','## 有效监督与排除','',
            '| 组 | 口径 | 每候选监督 | 每曝光监督 | 曝光中位数 | 监督 / 全部生成 | 基础设施故障 / 候选 | B1 答对 / 环境有效 |',
            '|---|---|---:|---:|---:|---:|---:|---:|']
    for g,label,x in panels():
        correct=frac(x['teacher_correct'],x['valid']) if g=='B1' else '未判分'
        block.append(f"| {g} | {label} | {display(x['loss_per_candidate'])} | {display(x['loss_per_exposure'])} | {display(x['median_loss_per_exposure'],1)} | {frac(x['loss_tokens'],x['generated_tokens'])} | {frac(x['env_failures'],x['candidates'])} | {correct} |")
    block+=['','B1 通过判分后仍须至少一次 Python 成功执行才能进入离线训练。A1、A2 只按基础设施故障过滤，未用作答正确性或是否超长筛选。下表为互斥排除原因及题数。','',
            '| 组 | 口径 | 排除项 |','|---|---|---|']
    for g,label,x in panels():
        reasons='、'.join(f'{reason} × {v}' for reason,v in sorted(x['exclusions'].items())) or '无'
        block.append(f'| {g} | {label} | {reasons} |')
    block+=['']
    for k in ('added','cumulative'):
        c=m['comparison'][k]
        block.append(f"**{LABELS[k]}**共 {c['n']} 题，三组都实际训练 {c['all_eligible']} 题。"
                     f"A2 与 A1 的监督 token 总量比为 {display(c['ratio'])}。"
                     f"两组共同曝光的 {c['paired_valid']} 题上，总量比为 {display(c['paired_token_ratio'])}，"
                     f"逐题差中位数为 {display(c['paired_median_delta'],1)} token。")
        block.append('')
    block+=['监督范围变化也改变了每题监督量及计算成本。扩量同时改变任务数和更新步数，单个种子不足以分离各项作用。',
            '','## 训练轨迹行为','',
            '按环境有效候选统计，包括 B1 未通过者。纠错指首次执行错误后，在更晚的助手轮中至少一次 Python 执行成功。A1、A2 训练时没有判分，不能据此声称最终答对。','',
            '| 组 | 口径 | 轮数均值 / 中位数 | 执行错误 / Python | 纠错 / 有错轨迹 | 无效调用 / 总调用 | 提交 / 有效 |',
            '|---|---|---:|---:|---:|---:|---:|']
    for g,label,x in panels():
        block.append(f"| {g} | {label} | {display(x['mean_turns'])} / {display(x['median_turns'],1)} | {frac(x['python_errors'],x['python_calls'])} | {frac(x['corrected'],x['error_episodes'])} | {frac(x['invalid_tool_calls'],x['tool_calls'])} | {frac(x['submitted'],x['valid'])} |")
    block+=['','| 组 | 口径 | 轮次耗尽 / 有效 | token 耗尽 / 有效 | 第十轮发生 token 耗尽 | 成功执行后未提交 | 重复执行 / Python | 短代码 / Python |',
            '|---|---|---:|---:|---:|---:|---:|---:|']
    for g,label,x in panels():
        block.append(f"| {g} | {label} | {frac(x['turn_limit'],x['valid'])} | {frac(x['token_limit'],x['valid'])} | {x['token_stop_at_turn_cap']} | {x['has_output_no_submit']} | {frac(x['repeated_python'],x['python_calls'])} | {frac(x['short_python'],x['python_calls'])} |")
    block+=['','主停止原因互斥。达到第十轮仍可能以 token 限额结束，完整观察放不下也可触发该限额。CSV 同时给出轮次到顶、后缀恰好满额及二者交集。'
            '重复执行只计单题内去掉首尾空白后代码完全相同的后续调用。短代码定义为不超过 80 字符。成功执行后未提交可能仍以普通文本给出答案。',
            '','## 时间、设备与存储开销','',
            '| 组 | 口径 | 训练墙钟 h | 八卡上界 GPU·h | 轨迹累加 s | 生成 s | 更新 s | 工具 s | CPU s / 记录数 |',
            '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for g,label,x in panels():
        block.append(f"| {g} | {label} | {x['wall_s']/3600:.3f} | {x['gpu_hours_upper']:.3f} | {x['rollout_seconds']:.1f} | {x['generation_seconds']:.1f} | {x['update_seconds']:.1f} | {x['tool_seconds']:.1f} | {x['cpu_s']:.1f} / {x['cpu_samples']} |")
    block+=['','R1 墙钟沿用各组原记录，B1 含首次 B0 开发题。R2 按控制器每次完整启动至退出计时，含加载、保存、等待和同档失败重试。双副本演示并发只算一次墙钟。首阶段双教师完成后进行了兼容接口交接，该窗口以两份教师哈希和原守护进程实际退出时刻核算。轨迹总时与生成、工具、CPU 项存在包含或重叠，不能相加。设备角色按进度标记间隔统计，不能等同于 GPU 核心利用率。项目总预算另以 watchdog 账本为准。',
            '','下表统计所有 R2 尝试，含超出最后共同前缀的开销。加载时间可包含恢复过程，保存字节计写入总量。','',
            '| 组 | 锁定档角色 GPU·h | 额外阶段 s | 未闭合窗口 | 超前轨迹 / 步 / 缓存 | 保存次数 / 秒 | 写入 GiB | 恢复次数 / 秒 |',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
    for g in GROUPS:
        q=m['timing'][g]
        x=m['groups'][g]['execution']
        block.append(f"| {g} | {q['kept']['role_gpu_h']:.3f} | {q['extra']['wall_s']:.1f} | {q['kept']['incomplete_windows']+q['extra']['incomplete_windows']} | {x['beyond_lock_rows']} / {x['beyond_lock_steps']} / {x['beyond_lock_cache']} | {x['committed_checkpoints']} / {x['checkpoint_s']:.1f} | {x['checkpoint_bytes']/2**30:.2f} | {x['restores']} / {x['restore_s']:.1f} |")
    block+=['','## 可追溯核验','',
            '| 组 | 首个新增更新编号 | 首批 FP32 改变层组 | 首批 BF16 改变层组 | 新增最大裁剪前梯度范数 | 新增逐 token 加权损失 | 更新阶段显存峰值 MiB |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for g in GROUPS:
        first=m['groups'][g]['first_r2_update']
        x=m['groups'][g]['added']
        if first:
            peak=max(x['peak_mib'])
            block.append(f"| {g} | {first['optimizer_step']} | {first['fp32_groups']}/26 | {first.get('bf16_groups','—')}/26 | {display(x['grad_norm_max'],4)} | {display(x['mean_token_loss'],6)} | {peak:.1f} |")
    block+=['','峰值取更新日志记录的各卡进程内 allocated 最高水位，可能含加载及生成，未涵盖独立教师进程。B1 损失为交叉熵，A1 和 A2 为 KL(学生 ‖ 教师)，三组的绝对值不宜直接比较。','',
            '- 对齐候选索引、任务、来源簇和逐题种子，按真实优化器批次核对顺序、策略版本、有效序列长度与监督位置数。B1 样本与落盘缓存逐条对照。仅纳入最终锁定游标内已消费的有效样本。',
            '- 从每轮助手起止位置重建角色数组。首轮或全程掩码按组选择，提示、工具上下文不受监督，已生成的停止符保留。目标位置 i 对应预测状态 i−1，CSV 区间为左闭右开。输入包含工具上下文不表示其参与标签损失。',
            '- 检查首批 FP32 更新层组与哈希、已记录的教师冻结标识、每步有限损失和梯度、学习率、梯度张量数与尾批。这里核对已落盘证据，未重新运行模型或重算分布。模型数值与检查点状态的独立验证另见父状态导入和最终权重校验记录。',
            '- 未闭合的进程窗口不纳入该表的墙钟，详见 train_windows.csv。失败重试、超前轨迹、归档和回退不计入主结果曝光，实际资源仍计入总预算。',
            '',f"R2 方案 SHA-256 为 {m['plan']}。最终锁定记录 SHA-256 为 {m['lock_sha256']}。",'']
    return '\n'.join(block)


if __name__=='__main__':
    import r2base
    result=audit(r2base)
    print('training audit',result['route'],result['n'],
          {g:result['groups'][g]['cumulative']['loss_tokens'] for g in GROUPS})
