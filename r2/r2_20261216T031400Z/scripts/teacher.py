"""T0 only. Never uses student generations or answers to choose timing, model or task."""
from r2base import *
import fcntl
T=D/'t0'
TP=read(T/'plan.json');S=sha(T/'plan.json')
def verify_protocol():
    verify()
    assert S==(T/'plan.sha256').read_text().strip() and TP['parent_plan']==H and TP['deadline']==end
    for k,v in TP['files'].items():assert sha(D/k)==v,k
    assert TP['teacher_rev']==P['teacher_rev'] and TP['teacher_hash']==p1['teacher_hash']
    assert TP['inputs']==p1['eval_ids'] and TP['limits']==dict(seed=42,sample=False,thinking=False,max_turns=10,max_calls=9,tool_chars=2000,whole_suffix=4096)
    assert read(D/'final_lock.json')==common() and common()['n'] in (704,720)
    assert read(D/'state.json')['phase'] not in ['rollout','updated','replay','checkpoint','load','dual']
def note(phase,devices,**kw):
    d=dict(at=now(),group='T0',phase=phase,devices=devices,**kw)
    atomic(T/'state.json',d);append(T/'logs/progress.jsonl',d)
    info('T0',phase,kw)
def mark(what,**kw):
    append(T/'logs/decisions.jsonl',{'at':now(),'action':what,**kw})
def wait_for(file,limit):
    while not file.exists():
        if now()>min(end-900,limit):raise TimeoutError(str(file))
        time.sleep(.5)
    return read(file)
def rowfile(k,i):return T/'rows'/k/('%03d.json'%i)
def tasks(k):return TP['inputs'][k]
def validate(k,i,r):
    assert r['task_id']==tasks(k)[i] and r['group']=='T0' and r['split']==k and r['ordinal']==i
    assert r['plan']==H and r['supplement']==S and r['weight_hash']==TP['teacher_hash'] and r['replica'] in (1,6)
    st=r['stats']
    assert not st['sample'] and st['seed']==42 and st['turns']<=10 and st['python_calls']<=9
    assert len(r['roles'])==len(r['input_ids'])<=st['prompt_tokens']+4096
    assert st['generated_tokens']==sum(x>0 for x in r['roles'])
    assert not st['env_failure'] or not r['success']
def worker(first,generation):
    import safeenv
    assert Path(safeenv.__file__).resolve()==D/'scripts/safeenv.py'
    from pair import load_pair,signature
    from engine import tokenizer,weights_hash,seed_all,torch
    from corpus import Corpus
    st=now()
    seed_all();c=Corpus();c.load('train');tok=tokenizer();model=load_pair(first)
    def frozen():
        assert all(not p.requires_grad and p.grad is None for p in model.parameters())
        assert all(p.device.index in (first,first+1) for p in model.parameters())
        h=weights_hash(model);assert h==TP['teacher_hash'];return h
    h=frozen()
    sm=ROOT/'runs/p2'/p1['smoke_run']/'records.jsonl'
    assert sha(sm)==TP['probe_sha']
    refs=[v for v in lines(sm) if v['who']=='teacher']
    j=0 if first==1 else 1
    folder=T/'control'/generation
    atomic(folder/('ready%d.json'%first),dict(at=now(),pid=os.getpid(),loaded=now()-st,before=h),True)
    def work(k):
        c.load(k,final=True)
        for i,task in enumerate(tasks(k)):
            if rowfile(k,i).exists():continue
            if now()>=end-950:raise TimeoutError('closing reserve')
            if first==6 and (folder/'single.json').exists():break
            claim=T/'claims'/k/('%03d.json'%i)
            try:fd=os.open(claim,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
            except FileExistsError:continue
            with os.fdopen(fd,'w') as f:
                json.dump(dict(at=now(),group='T0',task=task,replica=first,split=k,ordinal=i,supplement=S),f)
                f.flush();os.fsync(f.fileno())
            start=now()
            info('claim',k,i,task)
            r=c.run(k,task,model,tok,42,False,4096,10)
            r.update(ordinal=i,split=k,replica=first,begin_wall=start,end_wall=now(),plan=H,run=D.name,
                     group='T0',supplement=S,weight_hash=h)
            validate(k,i,r)
            atomic(rowfile(k,i),r,True)
            info('end',k,i,'time',round(now()-start,2),'env',r['stats']['env_failure'])
        atomic(folder/(k+str(first)+'.json'),dict(at=now(),completed=True),True)
    gate=wait_for(folder/'probe_go.json',st+1000)
    before=now()
    v=c.run('train',refs[j]['task_id'],model,tok,42+j,False,1280,10,score=True)
    sig=lambda r:hashlib.sha256(json.dumps(signature(r),ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
    result=dict(before=before,after=now(),ref=sig(refs[j]),observed=sig(v),match=signature(v)==signature(refs[j]),
                seconds=now()-before,generated=v['stats']['generated_tokens'],python_calls=v['stats']['python_calls'],
                python_errors=v['stats']['python_errors'],grade=v['grade_method'],env_failure=v['stats']['env_failure'])
    atomic(folder/('probe%d.json'%first),result,True)
    sel=wait_for(folder/'allow.json',now()+900)
    if first in sel['active']:
        work('test')
        if wait_for(folder/'dev.json',end-900)['n']:work('dev')
    final=frozen()
    peaks={str(i):round(torch.cuda.max_memory_allocated(i)/2**20,2) for i in [first,first+1]}
    atomic(folder/('frozen%d.json'%first),dict(before=h,after=final,peak_mib=peaks,at=now(),start=st,supplement=S),True)
    info('frozen',first,final,peaks)
def student_timing():
    # Record counts and elapsed times, never compare success while scheduling.
    loads=lines(D/'logs/loads.jsonl')
    spent=0;est={}
    for g in GROUPS:
        n=0;pending=0;dur=0
        for k in ['dev','test']:
            path=D/'eval'/(g+'_'+k+'.jsonl')
            done=[]
            if path.exists():
                with path.open('rb') as fh:
                    for line in fh:
                        if line.endswith(b'\n'):done.append(json.loads(line)['stats']['wall_seconds'])
            n+=len(done);dur+=sum(done)
            prior=TP['r1_means'][g][k]
            mean=(sum(done)+prior*16)/(len(done)+16)
            pending+=(len(tasks(k))-len(done))*mean
        if not any(r['group']==g and r['mode']=='eval' for r in loads):pending+=165
        est[g]=dict(positions=n,wall_sum=dur,estimated_seconds=pending)
        spent+=pending
    return est,spent
def main():
    folder=T/'control'/'initial'
    folder.mkdir(exist_ok=False)
    procs={};start=now()
    def health():
        for first,p in procs.items():
            code=p.poll()
            if code is not None and (code!=0 or not (folder/('frozen%d.json'%first)).is_file()):
                raise RuntimeError(('replica failure',first,code))
    def devices():
        return [d for x,p in procs.items() if p.poll() is None for d in (x,x+1)]
    def waitset(names,timeout):
        stop=now()+timeout
        while not all((folder/n).exists() for n in names):
            health()
            if now()>stop:raise TimeoutError(names)
            time.sleep(1)
        return [read(folder/n) for n in names]
    def phase(k):
        count=0;rows={};last=0
        while len(rows)<len(tasks(k)):
            health()
            if now()>end-905:raise TimeoutError(k)
            for i in range(len(tasks(k))):
                if i in rows:continue
                p=rowfile(k,i)
                if p.is_file():
                    r=read(p);validate(k,i,r);rows[i]=r
            if count!=len(rows) or now()-last>150:
                count=len(rows);last=now()
                seq=sorted(rows.values(),key=lambda v:v['end_wall'])
                errors=sum(r['stats']['env_failure'] for r in seq)
                if len(seq)>=6 and sum(r['stats']['env_failure'] for r in seq[-12:])>=3 and not (folder/'single.json').exists():
                    atomic(folder/'single.json',dict(at=now(),reason='three infra failures among recent tasks'),True)
                    mark('limit future claims to first replica',split=k,completed=count)
                x=devices()
                note(k,x,complete=count,target=len(tasks(k)),env_errors=errors)
                if count and (count<=4 or count%4==0 or count==len(tasks(k))):
                    prior=98
                    duration=seq[-1]['end_wall']-min(r['begin_wall'] for r in seq)
                    obs=sum(r['stats']['wall_seconds'] for r in seq)
                    eff=max(1,min(len(active),obs/max(duration,.1))) if not (folder/'single.json').exists() else 1.
                    rate=(obs+8*prior)/(count+8)
                    if count>=16 and eff<1.08 and len(active)>1 and not (folder/'single.json').exists():
                        atomic(folder/'single.json',dict(at=now(),reason='insufficient effective concurrency'),True)
                    left=(len(tasks(k))-count)*rate/eff
                    student,sl=student_timing()
                    q=dict(at=now(),split=k,done=count,remaining_s=left,mean_s=rate,speedup=eff,
                        students=student,students_left_s=sl,critical_finish_bj=iso(now()+max(sl,left),8))
                    atomic(T/'forecast.json',q);append(T/'logs/forecast.jsonl',q)
            if len(rows)==len(tasks(k)):break
            if all(p.poll() is not None for p in procs.values()):raise RuntimeError('replicas stopped early')
            time.sleep(4)
        ordered=[rows[i] for i in range(len(tasks(k)))]
        assert len(set(r['task_id'] for r in ordered))==len(tasks(k))
        path=T/'eval'/('T0_'+k+'.jsonl')
        with path.open('xb') as f:
            for r in ordered:f.write((json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n').encode())
            f.flush();os.fsync(f.fileno())
        assert lines(path)==ordered
        mark('complete',split=k,positions=len(ordered),hash=sha(path))
        return ordered
    for first in [1,6]:
        with (T/'logs'/('replica%d.log'%first)).open('ab') as log:
            p=subprocess.Popen([PY,'-B','-u',__file__,'worker',str(first),folder.name],env=env(),stdout=log,stderr=subprocess.STDOUT)
            procs[first]=p
            note('load',devices(),pids=[v.pid for v in procs.values()])
        time.sleep(4)
    waitset(['ready1.json','ready6.json'],900)
    note('probe',devices())
    atomic(folder/'probe_go.json',dict(at=now()),True)
    results=waitset(['probe1.json','probe6.json'],700)
    wall=max(r['after'] for r in results)-min(r['before'] for r in results)
    speed=TP['probe_baseline_s']/wall
    assert results[0]['match'] and not results[0]['env_failure'],'teacher consistency gate'
    active=[1,6] if speed>=1.10 and results[1]['match'] and not results[1]['env_failure'] else [1]
    sel=dict(active=active,replicas=results,speed=speed,seconds=wall,serial_s=TP['probe_baseline_s'],at=now())
    mark('probe',**sel)
    atomic(folder/'allow.json',sel,True)
    note('test',devices(),complete=0,target=85)
    test=phase('test')
    assert len(test)==85
    waitset(['test%d.json'%g for g in active],100)
    rate=sum(r['stats']['wall_seconds'] for r in test)/len(test)
    wall=max(r['end_wall'] for r in test)-min(r['begin_wall'] for r in test)
    eff=1 if (folder/'single.json').exists() else max(1,min(len(active),len(test)*rate/wall))
    expected=38*rate*1.20/eff
    student,sl=student_timing()
    do_dev=expected+4500<end-now() and sl+1800<end-now()
    choice=dict(n=38 if do_dev else 0,at=now(),dev_s=expected,remaining_s=end-now(),student_remaining_s=sl)
    mark('dev selection',**choice)
    atomic(folder/'dev.json',choice,True)
    dev=[]
    if do_dev:
        note('dev',devices(),complete=0,target=38)
        dev=phase('dev')
    note('verify',devices())
    checks=waitset(['frozen1.json','frozen6.json'],420)
    assert all(r['before']==r['after']==TP['teacher_hash'] for r in checks)
    for p in procs.values():assert p.wait(timeout=90)==0
    result=dict(group='T0',plan=H,supplement=S,test=len(test),dev=len(dev),weight_hash=TP['teacher_hash'],
       input_sha256={p.name:sha(p) for p in (T/'eval').glob('*.jsonl')},start=start,end=now(),test_wall_s=wall,
       test_mean_episode_s=rate,test_effective_parallelism=eff,checks=checks,probes=sel)
    atomic(T/'done.json',result,True)
    note('done',[],test=len(test),dev=len(dev))
if __name__=='__main__':
    verify_protocol()
    if sys.argv[1]=='run':
        with (T/'control/teacher.lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);main()
    else:
        assert sys.argv[1]=='worker'
        worker(int(sys.argv[2]),sys.argv[3])
