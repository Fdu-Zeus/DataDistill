"""Freeze an additive T0 evaluation protocol without changing the R2 plan or student modes."""
from r2base import *
T=D/'t0'
def main():
    verify()
    assert D.name=='r2_20261216T031400Z' and H=='8180205eca92b34e877c53fbd9b3bd874f05245ef54c3feab8e9c387817fb567'
    assert end==1797516840 and common()['n'] in (704,720)
    assert not (T/'plan.json').exists()
    for k in ['logs','eval','rows/test','rows/dev','claims/test','claims/dev','analysis','control','original']:
        (T/k).mkdir(parents=True,exist_ok=True)
    paths={};previous=read(D/'control/offline_sources.json')
    for k in ('package_r2.py','finalreport.py','offline.py'):
        f=D/'scripts'/k
        assert sha(f)==previous[k] and str(f.relative_to(ROOT)) not in P['files']
        shutil.copyfile(f,T/'original'/k)
        paths['t0/original/'+k]=sha(f)
    for name in ['teacher.py','teacherwatch.py','supplement.py']:
        f=D/'scripts'/name
        compile(f.read_bytes(),str(f),'exec')
        paths['scripts/'+name]=sha(f)
    probe=read(D/'control/probe_result.json')
    assert probe['accept']
    sm=ROOT/'runs/p2'/p1['smoke_run']/'records.jsonl'
    teacher=[v for v in lines(sm) if v['who']=='teacher']
    assert len(teacher)>=2 and not set(v['task_id'] for v in teacher)&set(sum(p1['eval_ids'].values(),[]))
    r1={g:{k:[r['stats']['wall_seconds'] for r in lines(R1/(g+'_'+k+'.jsonl'))] for k in ['dev','test']} for g in GROUPS}
    event=now()
    data=dict(name='R2 T0 formal evaluation supplement v1',time=event,utc=iso(event),beijing=iso(event,8),run=D.name,
        parent_plan=H,run_id=D.name,original=H1,deadline=end,deadline_beijing=iso(end,8),student_lock_policy='Use highest completed common n from 704 or 720 at original final lock, before scores. No further training.',
        teacher_rev=P['teacher_rev'],teacher_hash=p1['teacher_hash'],teacher='Qwen/Qwen3.5-9B',frozen=True,teacher_parameters=P['teacher_frozen'],
        cpu_quota=32,ram_bytes=274877906944,logical_gpu_memory_MiB=20480,teacher_devices=[[1,2],[6,7]],student_devices=[0],
        inputs=p1['eval_ids'],limits=dict(seed=42,sample=False,thinking=False,max_turns=10,max_calls=9,tool_chars=2000,whole_suffix=4096),
        isolation='R2 safeenv.py verified and preloaded before importing pair.py, same grader and Corpus, individual isolated Python subprocess per episode; test then budgeted dev, no retry, no selective replay',
        gate='Start only after common lock and release of optimizer/gradients. Compare P2 excluded probe IDs on each teacher against prior serial signature, grade and tool outputs. Drop second if speedup <1.10 or repeated infrastructure faults. One claim per task, never duplicate.',
        evaluation='T0 test 85 required; T0 dev 38 only when time permits. Four fixed students 492 positions independently unchanged. Original diagnostic separate after students. Full delivery requires completed T0 test, all four main panels and final audit.',
        statistics=dict(bootstrap_unit='source cluster',seed=42,draws=5000,paired=True,gap='Only if T0-B0>=5pp and paired CI lower bound >0; unrestricted signed ratio',cohorts=['four-way','five-way','own valid','full conservative'],test_n=85),
        probe_sha=sha(sm),probe_baseline_s=probe['serial']['seconds'],r1_means={g:{k:statistics.mean(t) for k,t in v.items()} for g,v in r1.items()},
        duration_rule='Actual task means with R1 pseudo counts. T0 test first. Conditional dev requires 20% timing margin plus 75 min reserved; independently sample student timing without reading correctness for scheduling.',
        files=paths,api_usd=0,resource_extension_s=0)
    atomic(T/'plan.json',data,True)
    s=sha(T/'plan.json')
    with (T/'plan.sha256').open('x') as f:f.write(s+'\n')
    append(T/'changes.jsonl',dict(at=event,action='user authorized fifth evaluation under unchanged deadline. Training and initial scoring unmodified.',base=H,supplement=s,before=common()['n'],state=read(D/'state.json')))
    print('supplement',s,iso(event,8),round((end-event)/3600,2))
if __name__=='__main__':main()
