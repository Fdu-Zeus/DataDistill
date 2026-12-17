"""One guarded job. Frozen B0 -> B1 -> A1 -> A2 -> common evaluation.
Run only with scripts/guard.py p3. Resume uses the original plan, data and checkpoint."""
import os,sys,re,shutil,time,subprocess,math,statistics
from corpus import *
from pathlib import Path
P=read(R/'configs/formal.json')
H=digest(R/'configs/formal.json')
tag=os.environ['OPD_RUN']
original=os.getenv('OPD_RESUME') or tag
assert re.fullmatch('p3_[0-9]+',original) and tag.startswith('p3_')
D=R/'runs/p3'/original
CK=R/'checkpoints'/('formal_'+original)
cap,turns=P['max_tokens'],P['max_turns']
N=P['n']
S=P['seconds']
budget=float(os.environ['OPD_STOP'])
groups=P['groups']
A=groups[1:]
def status(g,phase,left,**details):
    d=dict(run=tag,original_run=original,group=g,phase=phase,at=time.time(),
           remaining_estimate_s=round(left,1),**details)
    d['predicted_overrun']=time.time()+left>budget
    save(D.parent/'state.json',d)
    append(D/'progress.jsonl',d)
    info(g,phase,details,'remaining_h',round(left/3600,2),'risk',d['predicted_overrun'])

def episode_path(g):
    return D/(g+('_demos.jsonl' if g=='B1' else '_rollouts.jsonl'))
def verify_plan(c):
    assert digest(D/'plan.json')==H and P['fits'] and P['seed']==42
    assert N==len(set(P['ids'])) and P['ids']==[i for i in c.order() if i not in P['smoke_excluded']][:N]
    assert all(c.ids[k]==P['eval_ids'][k] for k in ('dev','test'))
    for g in groups:assert read(R/'configs'/(g+'.json'))['base']==H
def eval_once(g,s,tok,c,k,count=None):
    path=D/f'{g}_{k}.jsonl'
    old=events(path)
    wanted=c.ids[k][:count]
    assert [a['task_id'] for a in old]==wanted[:len(old)]
    assert all(a['plan']==H and a['group']==g for a in old)
    if k not in c.cache:c.load(k,final=True)
    total=P['eval_count']
    done=sum(1 for a in groups for b in ('dev','test') for _ in events(D/f'{a}_{b}.jsonl'))
    tm=[a['stats']['wall_seconds'] for a in old]
    for i in wanted[len(old):]:
        if time.time()>budget-180:raise TimeoutError('evaluation time limit')
        estimate=(total-done)*max(S['eval_episode'],statistics.mean(tm) if tm else 0)+300
        status(g,'B0_init' if count else 'evaluation',P['forecast_seconds'] if count else estimate,
               split=k,completed=done,total=total,task_id=i,devices=[0])
        rec=c.run(k,i,s,tok,42,False,cap,turns)
        rec.update(plan=H,group=g,run=tag)
        append(path,rec);tm.append(rec['stats']['wall_seconds']);done+=1
    assert len(events(path))==len(wanted)
def forecast(g,rows,steps):
    future=A[A.index(g)+1:]
    estimates={}
    for a in A:
        teacher=a=='B1'
        base=S['teacher' if teacher else 'student']+S['sft_step' if teacher else 'opd_step']/2+1.5
        if a==g and rows:
            measured=(sum(v['stats']['wall_seconds'] for v in rows)+sum(v['update_seconds'] for v in steps))/len(rows)
            base=max(base,(len(rows)*measured+8*base)/(len(rows)+8))
        estimates[a]=1.45*base
    left=sum(estimates[a]*N for a in future)+estimates[g]*(N-len(rows))
    return left+S['checkpoints']*(len(future)+1)/3+S['setup']*len(future)/3+S['evaluation']+S['reserve']
def rewind(path,length):
    a=events(path);assert len(a)>=length
    if len(a)>length:
        backup=path.with_suffix('.prior_'+tag+'.jsonl')
        assert not backup.exists()
        shutil.copyfile(path,backup)
        tmp=path.with_suffix('.rewind')
        with tmp.open('x') as f:
            for row in a[:length]:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
            f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    return a[:length]
def is_valid(g,r):
    return (not r['stats']['env_failure'] and (g!='B1' or r['success'] and r['stats']['python_calls']>r['stats'].get('python_errors',0)))
def train(g,c):
    from engine import seed_all,tokenizer,load_model,Engine,weights_hash,peaks
    start=time.time()
    seed_all()
    b1=g=='B1'
    box=CK/g
    assert g in A and all((D/(a+'_done.json')).exists() for a in A[:A.index(g)])
    status(g,'loading',forecast(g,[],[]),step=0,devices=[0,1,2])
    tok=tokenizer();s=load_model('2B')
    sh=weights_hash(s);assert sh==P['student_hash']
    if b1 and not (D/'B0_start.json').exists():
        eval_once('B0',s,tok,c,'dev',1)
        save(D/'B0_start.json',dict(student=sh,plan=H))
        c.cache.pop('dev',None)
    assert read(D/'B0_start.json')==dict(student=sh,plan=H)
    t=load_model('9B')
    th=weights_hash(t);assert th==P['teacher_hash']
    c.load('train')
    seed_all()
    e=Engine(s,t,g,lr=P['lr'])
    path=episode_path(g);up=D/(g+'_steps.jsonl')
    consumed=prior=cursor=last_ck=0
    if (box/'state.pt').is_file():
        x=e.restore(box/'state.pt')
        assert x['plan']==H and x['group']==g and x['original_run']==original
        cursor=x['cursor'];consumed=x['consumed'];prior=x['wall_s'];last_ck=e.step
        info('resumed',g,e.step,cursor)
    rows=rewind(path,cursor);steps=rewind(up,e.step)
    assert [r['task_id'] for r in rows]==P['ids'][:cursor]
    assert all(r['group']==g and r['plan']==H for r in rows)
    assert consumed==sum(r['batch'] for r in steps)
    pending=[v for v in rows if is_valid(g,v)][consumed:]
    def elapsed():return prior+time.time()-start
    def ckpt(force=False):
        nonlocal last_ck
        if not e.step or (not force and e.step!=1 and e.step%P['save_every']!=0):return
        status(g,'checkpoint',forecast(g,rows,steps),step=e.step,cursor=cursor,devices=list(range(3,8)))
        x=e.checkpoint(box,dict(plan=H,original_run=original,group=g,settings=P,
                               consumed=consumed,cursor=cursor,wall_s=elapsed()))
        x.update(group=g,run=tag,cursor=cursor)
        append(D/'checkpoints.jsonl',x);last_ck=e.step
        info('saved',x)
    def ensure_time():
        if time.time()+S['evaluation']+max(900,S['save']*2+300)>budget:
            if e.step and time.time()+S['save']+30<budget:ckpt(True)
            status(g,'insufficient_time',forecast(g,rows,steps),step=e.step,cursor=cursor)
            raise TimeoutError('stopping to protect independent evaluation window')
    def consume(final):
        nonlocal consumed
        while len(pending)>=P['accumulation'] or (final and pending):
            ensure_time()
            batch=pending[:P['accumulation']]
            status(g,'backward',forecast(g,rows,steps),cursor=cursor,step=e.step,batch=len(batch),
                   devices=[0,3,4,5,6,7] if b1 else list(range(8)))
            v=e.update(batch,verify=e.step==0)
            v.update(run=tag,plan=H,global_step=e.step,cursor=cursor,wall_s=elapsed(),
                     episode_seconds=sum(r['stats']['wall_seconds'] for r in batch))
            v['seconds_including_batch']=v['update_seconds']+v['episode_seconds']
            assert v['optimizer_step']==len(steps)+1 and v['loss_tokens']>0
            append(up,v);steps.append(v)
            consumed+=len(batch);del pending[:len(batch)]
            status(g,'updated',forecast(g,rows,steps),step=e.step,cursor=cursor,exposures=consumed,
                   loss=v['loss'],grad_norm=v['grad_norm'],loss_tokens=v['loss_tokens'],peak_mib=v['peak_mib'])
            ckpt()
    consume(cursor==N)
    while cursor<N:
        # B1 materializes complete, independent teacher blocks. No policy input to the teacher.
        stop=min(N,cursor+(P['demo_block']-cursor%P['demo_block'] if b1 else 1))
        while cursor<stop:
            ensure_time()
            i=P['ids'][cursor]
            status(g,'teacher_demo' if b1 else 'rollout',forecast(g,rows,steps),
                   cursor=cursor,total=N,step=e.step,task_id=i,devices=[1,2] if b1 else [0])
            rec=c.run('train',i,t if b1 else s,tok,42+cursor,not b1,cap,turns,score=b1)
            rec.update(group=g,plan=H,run=tag,index=cursor,policy_step=None if b1 else e.step)
            append(path,rec);rows.append(rec);cursor+=1
            if not b1 and is_valid(g,rec):pending.append(rec)
            if len(rows)>=8 and all(r['stats']['env_failure'] for r in rows[-8:]):
                ckpt(True);raise RuntimeError('8 consecutive environment failures')
        if b1:
            cached=events(path)
            assert len(cached)==cursor and cached==rows
            pending[:]=[v for v in cached if is_valid(g,v)][consumed:]
        consume(cursor==N)
    assert e.step>0 and consumed==sum(is_valid(g,v) for v in rows) and not pending
    if last_ck!=e.step or read_last_cursor(D/'checkpoints.jsonl',g)!=N:ckpt(True)
    sa=weights_hash(s);ta=weights_hash(t)
    assert ta==th and sh!=sa and all(v.grad is None and not v.requires_grad for v in t.parameters())
    status(g,'export',forecast(g,rows,steps),cursor=N,step=e.step,devices=[0])
    s.save_pretrained(box/'model',safe_serialization=True)
    tok.save_pretrained(box/'model')
    vals=lambda k:sum(r['stats'][k] or 0 for r in rows)
    total=lambda k:sum(r[k] for r in steps)
    wall=elapsed()
    result=dict(run=tag,group=g,plan=H,candidates=N,rollouts=len(rows),exposures=consumed,
        env_failures=vals('env_failure'),teacher_before=th,teacher_after=ta,student_before=sh,student_after=sa,
        student_generated_tokens=0 if b1 else vals('generated_tokens'),teacher_generated_tokens=vals('generated_tokens') if b1 else 0,
        teacher_scoring_tokens=total('teacher_scoring_tokens'),teacher_context_tokens=total('teacher_context_tokens'),
        loss_tokens=total('loss_tokens'),steps=e.step,wall_s=wall,gpu_hours_upper=wall*8/3600,
        cpu_s=vals('cpu_seconds'),cpu_samples=sum(v['stats']['cpu_seconds'] is not None for v in rows),
        tool_seconds=vals('tool_seconds'),rollout_seconds=vals('wall_seconds'),update_seconds=total('update_seconds'),
        mean_token_loss=sum(a['loss']*a['loss_tokens'] for a in steps)/total('loss_tokens'),
        checkpoint=str(box/'state.pt'),export=str(box/'model'),steps_sha=digest(up),episodes_sha=digest(path),**peaks())
    save(D/(g+'_done.json'),result)
    status(g,'group_complete',forecast(g,rows,steps),step=e.step,cursor=cursor,exposures=consumed)
def read_last_cursor(path,g):
    ck=[v for v in events(path) if v['group']==g]
    return ck[-1]['cursor'] if ck else -1
def evaluate(g,c):
    from engine import seed_all,tokenizer,load_model,weights_hash,torch
    seed_all();tok=tokenizer()
    # Use the exact base architecture and the trained master's BF16 view. Avoid config migration at reload.
    s=load_model('2B')
    expected=P['student_hash']
    assert weights_hash(s)==expected
    if g!='B0':
        m=read(D/'training.json')[g]
        expected=m['student_after']
        data=torch.load(CK/g/'state.pt',map_location='cpu',weights_only=False,mmap=True)
        assert data['extra']['plan']==H and data['group']==g and data['step']==m['steps']
        assert data['names']==[name for name,_ in s.named_parameters()]
        with torch.no_grad():
            for w,x in zip(s.parameters(),data['master']):w.copy_(x.to(torch.bfloat16))
        del data
        assert weights_hash(s)==expected
    info('evaluation_verified',g,expected)
    for k in ('dev','test'):eval_once(g,s,tok,c,k)

def finalize():
    from metrics import report
    metrics=report(D);assert metrics['manifest_checked']
    data=read(D/'training.json')
    train=['','## 训练曝光和成本','',
        '| 组别 | 候选 | 曝光 | 学生生成 | 教师生成 | 教师评分 | 教师上下文 | 监督 token | 更新步 | 组耗时 h | 逻辑 GPU·h 上界 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for g,a in data.items():
        train.append(f"| {g} | {a['candidates']} | {a['exposures']} | {a['student_generated_tokens']} | {a['teacher_generated_tokens']} | {a['teacher_scoring_tokens']} | {a['teacher_context_tokens']} | {a['loss_tokens']} | {a['steps']} | {a['wall_s']/3600:.3f} | {a['gpu_hours_upper']:.3f} |")
    train.extend(['','B1 教师演示独立生成后按执行与判分筛选，CE 曝光只计通过者。A1 与 A2 的教师上下文按非填充输入计，评分按实际计算分布的位置计。每个更新步是一次优化器更新。每组按八卡分配时间计上界，含加载、等待和导出，B1 含 B0 首题初始化。预算账本另计中断与重试。','',f'原始记录位于 runs/p3/{original}/，方案 SHA-256 为 {H}。'])
    with (D/'P3_RESULTS.md').open('a') as f:f.write('\n'.join(train)+'\n')
    def publish(name):
        dest=R/'reports'/name
        tmp=dest.with_suffix('.new')
        shutil.copyfile(D/name,tmp)
        os.replace(tmp,dest)
    publish('P3_RESULTS.md')
    status('P3','results_ready',60,root=str(D),devices=[])
    import closing
    closing.finish(D)
    for name in ['FINAL_REPORT.md','EXPERIMENT_AUDIT.md','FAILURE_ANALYSIS.md','INTERVIEW_TECHNICAL_NOTES.md']:publish(name)
    status('P4','complete',0,root=str(D),devices=[])
def main():
    c=Corpus()
    if len(sys.argv)>1:
        verify_plan(c)
        _,action,g=sys.argv
        if action=='train':train(g,c)
        elif action=='eval':evaluate(g,c)
        else:raise ValueError(action)
        return
    if tag==original:
        D.mkdir(mode=0o700)
        shutil.copyfile(R/'configs/formal.json',D/'plan.json')
        for g in groups:shutil.copyfile(R/'configs'/(g+'.json'),D/(g+'.json'))
    verify_plan(c)
    def invoke(mode,g):
        args=[sys.executable,'-u',__file__,mode,g]
        offset=(D.parent/(tag+'.log')).stat().st_size if (D.parent/(tag+'.log')).is_file() else 0
        try:
            subprocess.run(args,check=True)
        except subprocess.CalledProcessError as exc:
            # A single cold restart only for a recorded virtual-memory accounting failure.
            # Other failures and non-finite gradients stop the job, never trigger selection.
            log=D.parent/(tag+'.log')
            if not log.is_file():raise
            with log.open('rb') as f:
                f.seek(offset);tail=f.read()[-32768:]
            if b'HAMI-core' not in tail or not (b'OOM 184467' in tail or b'usage=-' in tail):raise
            if mode!='train' or time.time()+S['evaluation']+S['reserve']>=budget:raise
            redo=D/'recovery_attempts.jsonl'
            if any(x['group']==g for x in events(redo)):raise
            append(redo,dict(group=g,run=tag,at=time.time(),cause='virtual allocator accounting',exit_code=exc.returncode))
            info('one_cold_restart',g)
            time.sleep(10)
            subprocess.run(args,check=True)
    train_data={}
    for g in A:
        result=D/(g+'_done.json')
        if not result.exists():invoke('train',g)
        item=read(result)
        assert item['plan']==H and item['steps_sha']==digest(D/(g+'_steps.jsonl')) and item['episodes_sha']==digest(episode_path(g))
        assert item['teacher_before']==item['teacher_after']==P['teacher_hash']
        assert item['student_before']==P['student_hash']!=item['student_after']
        train_data[g]=item
    save(D/'training.json',train_data)
    for g in groups:
        if any(len(events(D/f'{g}_{k}.jsonl'))<len(c.ids[k]) for k in ('dev','test')):
            invoke('eval',g)
        for k in ('dev','test'):
            rows=events(D/f'{g}_{k}.jsonl')
            assert [v['task_id'] for v in rows]==c.ids[k] and all(v['plan']==H and v['group']==g for v in rows)
    finalize()
if __name__=='__main__':main()
