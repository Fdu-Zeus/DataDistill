"""Detached CPU-only postprocessing. No SSH, tokens, or external services required."""
from r2base import *
import fcntl
OUT=D/'postprocess.json'
def status(phase,**kw):
    record=dict(phase=phase,at=iso(now()),beijing=iso(now(),8),remaining=end-now(),pid=os.getpid(),plan=H,**kw)
    atomic(OUT,record)
    print(record,flush=True)
def run(name,*args):
    status('running',script=name,args=args)
    t=now()
    assert end-t>105
    try:
        ret=subprocess.run([PY,'-B','-u',str(D/'scripts'/name),*args],env=env(),timeout=end-t-90)
        code=ret.returncode
    except subprocess.TimeoutExpired:
        code=124
    append(D/'audit_steps.jsonl',dict(at=now(),duration=now()-t,script=name,sha256=sha(D/'scripts'/name),args=args,code=code))
    return code
def main():
    verify()
    base={p.name:sha(p) for p in (D/'scripts').glob('*.py')}
    atomic(D/'control/offline_sources.json',base)
    status('waiting_for_training')
    failures=[]
    # Once the experiment is locked, overlap CPU-only verification with inference.
    tasks={('postcheck.py','originals'):D/'control/verified_originals.json',
           ('trainaudit.py',):D/'analysis/training.json'}
    for g in A:tasks[('postcheck.py',g)]=D/('control/verified_'+g+'.json')
    while now()<end-120:
        watch=read(D/'watchdog.json')
        lock=(D/'final_lock.json').is_file()
        if watch['state']=='stopped':
            if watch['job'].get('stop_reason')=='SIGTERM' and watch['pid']==1863022 and now()-watch['job']['end']<240:
                time.sleep(15);continue
            status('stopped_before_evaluation',watchdog=watch['pid'],cause=watch['job'].get('stop_reason'))
            return 2
        if lock:
            verify()
            for job,dest in tasks.items():
                if dest.is_file() or job in failures:continue
                if len(job)==2 and job[1] in A and not (D/'exports'/(job[1]+'.json')).is_file():continue
                if run(*job):failures.append(job)
            if watch['state']=='completed':break
            if read(OUT)['phase']!='waiting_for_evaluation':status('waiting_for_evaluation',failed=failures)
        time.sleep(30)
    else:
        status('cutoff');return 124
    if run('r2analysis.py'):failures.append(('r2analysis.py',))
    if failures:
        status('audit_failed',failed=failures);return 3
    if run('finalreport.py'):
        status('report_failed');return 4
    if run('package_r2.py','final'):
        status('pack_failed');return 5
    file=D/(D.name+'_final.zip')
    status('ready_for_download',archive=file.name,sha256=sha(file),size=file.stat().st_size)
    return 0
if __name__=='__main__':
    with (D/'control/offline.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        sys.exit(main())
