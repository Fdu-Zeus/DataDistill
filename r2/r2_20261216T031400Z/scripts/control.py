"""Run in a dedicated process group under watch.py. No eval can inform training decisions."""
from r2base import *
from budget import forecast
import fcntl
def invoke(mode,g,n):
    logfile=D/'logs'/('%s_%s.log'%(mode,g))
    for attempt in range(2):
        progress(g,'start_'+mode,[],target=n)
        with logfile.open('ab') as f:
            offset=f.tell()
            code=subprocess.call([PY,'-B','-u',str(D/'scripts/worker.py'),mode,g,str(n)],env=env(),stdout=f,stderr=subprocess.STDOUT)
        progress(g,'exit_'+mode,[],code=code,target=n)
        if code in [0,75]:return code
        with logfile.open('rb') as f:
            f.seek(max(offset,logfile.stat().st_size-65536));tail=f.read()
        failed=D/'logs/recovery.jsonl'
        if (mode=='train' and attempt==0 and now()+P['eval_reserve']+P['safety']<end and b'HAMI-core' in tail and
            (b'OOM 184467' in tail or b'usage=-' in tail) and all(r['group']!=g for r in lines(failed))):
            append(failed,dict(group=g,at=now(),mode=mode,code=code,reason='HAMI accounting',latest=latest(g)))
            time.sleep(10)
        else:raise RuntimeError((mode,g,n,code))
def parallel(n):
    lo=latest('B1')['cursor']
    if all(cache(i).is_file() for i in range(lo,n)):return True
    quitfile=D/'control'/('halt_demo_'+str(n))
    procs={};target=n-lo;last_count=-1;seen=0;refresh=8
    progress('B1','start_dual',[1,2,6,7],cursor=lo,target=n)
    for first in [1,6]:
        with (D/'logs'/('demo%d.log'%first)).open('ab') as f:
            procs[first]=subprocess.Popen([PY,'-B','-u',str(D/'scripts/worker.py'),'demo',str(first),str(n)],env=env(),stdout=f,stderr=subprocess.STDOUT)
    while True:
        live=[d for first,p in procs.items() if p.poll() is None for d in [first,first+1]]
        if any(p.returncode not in [None,0] for p in procs.values()):quitfile.touch()
        existing=sorted(int(p.stem) for p in (D/'train/B1/cache').glob('*.json') if p.stem.isdecimal() and lo<=int(p.stem)<n)
        k=len(existing)
        if k!=last_count or not live:
            progress('B1','dual',live,cache_in_stage=k,cursor=lo,target=n,stage_candidates=target)
            last_count=k
        if k>=refresh or not live:
            rows=[read(cache(i)) for i in existing]
            for i,r in zip(existing,rows):checkrow('B1',r,i)
            if rows:
                busy=sum(v['stats']['wall_seconds'] for v in rows)
                wall=max(v['finished'] for v in rows)-min(v['began_stage'] for v in rows)
                factor=max(.8,min(1.95,(busy+P['demo_speedup']*300)/(wall+300)))
                atomic(D/'control/speed.json',dict(at=now(),factor=factor,observed=busy/wall,n=k,busy=busy,wall=wall))
                if any(all(v['stats']['env_failure'] for v in rows[i:i+8]) and existing[i+7]-existing[i]==7 for i in range(max(0,k-7))):
                    quitfile.touch()
                    raise RuntimeError('consecutive infrastructure failures')
            opt=forecast([n],'demo',None)[0]
            if opt['remaining_after']< -300 and common()['n']>P['start']:quitfile.touch()
            refresh=(k//16+1)*16
        if not live:break
        time.sleep(6)
    for p in procs.values():assert p.wait()==0,'demo exited unexpectedly'
    if quitfile.exists() or k!=target:return False
    checked=[v for v in lines(D/'logs/teachers.jsonl') if v['n']==n and v['before']==v['after']==p1['teacher_hash']]
    assert {v['first'] for v in checked}=={1,6}
    return True
def completed(g,n):
    a=latest(g)
    if a['cursor']!=n or a['pending']:return None
    rows=[x for x in lines(D/'logs/group_done.jsonl') if x['plan']==H and x['group']==g and x['cursor']==n
          and x['checkpoint']==a['sha256'] and x['teacher_after']==p1['teacher_hash']]
    return rows[-1] if rows else None
def runstage(n):
    decision('stage_start',n=n,previous=common()['n'],at_utc=iso(now()))
    if P['dual'] and not parallel(n):return False
    for g in A:
        if completed(g,n):continue
        if not forecast([n])[0]['fit'] and common()['n']>P['start']:return False
        if invoke('train',g,n)==75:return False
        assert completed(g,n)
    refs={g:latest(g) for g in A}
    hashes={'B0':p1['student_hash'],**{g:completed(g,n)['bf16'] for g in A}}
    for g,a in refs.items():
        assert a['plan']==H and a['group']==g and a['cursor']==n and len(a['pending'])==0 and Path(a['path']).stat().st_size==a['bytes']
    result=dict(n=n,groups=refs,hashes=hashes,plan=H,at=now())
    atomic(D/'control/common.json',result)
    append(D/'logs/common.jsonl',result)
    progress('all','common',[],cursor=n)
    return True
def training():
    while True:
        lo=common()['n']
        levels=[v for v in P['levels'] if v>lo]
        if not levels:break
        opts=forecast(levels)
        fits=[v['n'] for v in opts if v['fit']]
        if not fits:break
        maxjump=next((v for v in P['milestones'] if v>lo),lo+64)
        # When a full preferred stage cannot fit, take the largest budgeted common prefix below it.
        n=max(v for v in fits if v<=maxjump)
        if not runstage(n):
            decision('protect common and eval',unfinished=n,kept=common()['n'],actual={g:latest(g) for g in A})
            break
    v=common();n=v['n'];assert n>P['start']
    decision('select_by_elapsed_time',n=n,remaining=end-now())
    atomic(D/'selection.json',v,True)
    atomic(D/'final_lock.json',v,True)
    progress('all','locked',[],n=n,hashes=v['hashes'])
def main():
    verify()
    if not (D/'final_lock.json').exists():training()
    lock=read(D/'final_lock.json')
    assert lock==common() and lock['plan']==H
    for group in GROUPS:
        if (D/'control'/('eval_'+group+'.json')).exists():continue
        assert invoke('eval',group,lock['n'])==0
    wall=[]
    for g in GROUPS:
        for k in ['dev','test']:
            rows=lines(D/'eval'/(g+'_'+k+'.jsonl'))
            assert [v['task_id'] for v in rows]==p1['eval_ids'][k]
            assert all(v['weight_hash']==lock['hashes'][g] and v['plan']==H for v in rows)
            wall.extend(r['stats']['wall_seconds'] for r in rows)
    assert len(wall)==492
    if not (D/'diag_lock.json').exists():
        loads=[v['seconds'] for v in lines(D/'logs/loads.jsonl') if v['mode']=='eval']
        rate=1.15*max(statistics.mean(wall),statistics.mean(wall[-123:]))
        avail=end-now()-P['safety']-sum(loads)
        count=max([0]+[j for j in (16,32,64) if len(read(D/'manifests/diagnostic.json'))>=j and j*4*rate<avail])
        z=dict(at=now(),n=count,plan=H,rate=rate,available=avail,load=sum(loads),reserve=P['safety'])
        atomic(D/'diag_lock.json',z,True);decision('diagnostic_budget',selection=z)
    count=read(D/'diag_lock.json')['n'];done=0
    if count:
        for g in GROUPS:
            if not (D/'control'/('diagnostic_'+g+'.json')).exists() and invoke('diagnostic',g,count):break
            done+=1
    progress('all','evaluation_complete',[],n=lock['n'],planned=492,diagnostic=count if done==4 else 0)
if __name__=='__main__':
    with (D/'control/lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
