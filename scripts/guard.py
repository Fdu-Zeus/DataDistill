"""Single-host watchdog. Absolute wall deadline, process group cleanup and stage ledger."""
import os,time,datetime,json,fcntl,signal,sys,subprocess,threading,hashlib
from pathlib import Path
R=Path(__file__).resolve().parents[1]
os.chdir(R)
P=Path("runtime_budget.json")
def now(t):return datetime.datetime.fromtimestamp(t,datetime.timezone.utc).isoformat()
def write(path,obj):
    tmp=path.with_suffix('.pending')
    with tmp.open('w') as f:
        json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False); f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)
def main():
    if not __debug__ or os.getenv("PYTHONOPTIMIZE"):raise RuntimeError('Assertions are mandatory')
    os.umask(0o077)
    mode=sys.argv[1]
    signal.signal(signal.SIGHUP,signal.SIG_IGN)
    assert mode in ('p2','p3','p2lite','p2len')
    formal=mode=='p3'
    lock=open('.budget.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    b=json.loads(P.read_text())
    if any('end' not in j for j in b['jobs']):raise RuntimeError('Unreconciled job')
    assert b['user_authorized_stages']==['P1','P2','P3']
    stage=mode[:2].upper()
    t=time.time()
    # Conservative clock: also include the pause between P0 and P1 in the hard stop.
    absolute=b['windows'][0]['start']+48*3600
    if mode=='p2len':
        assert not any(x['probe']=='p3' for x in b['jobs'])
        assert any(x['probe']=='p2' and x['exit_code']==0 for x in b['jobs'])
    if formal:
        plan=json.loads(Path('configs/formal.json').read_text())
        assert Path('reports/FORMAL_EXPERIMENT_PLAN.md').stat().st_size>500
        assert Path('reports/P1_DATA_ENV.md').exists() and Path('reports/P2_SMOKE_AND_BUDGET.md').exists()
        assert plan['fits']
        forecast=plan['forecast_seconds']
        resume=os.getenv('OPD_RESUME')
        prev=[v for v in b['jobs'] if v['probe']=='p3']
        if resume:
            assert prev and any(v['tag']==resume for v in prev)
            old=Path('runs/p3')/resume
            assert (old/'plan.json').read_bytes()==Path('configs/formal.json').read_bytes()
            assert not (old/'FINAL_REPORT.md').exists()
            a=prev[-1].get('progress',{})
            if a.get('original_run')==resume:
                forecast=a.get('remaining_estimate_s',forecast)+plan['save_every']*plan['seconds']['train_per_candidate']*2
                if a.get('phase') in ('evaluation','results_ready'):forecast=a['remaining_estimate_s']+300
        else:
            assert not prev,'Use the original run and its frozen plan to resume'
        assert forecast<absolute-t-600
        assert all(json.loads(Path('configs/'+g+'.json').read_bytes())['base']==hashlib.sha256(Path('configs/formal.json').read_bytes()).hexdigest() for g in plan['groups'])
        for f,digest in plan['hashes'].items():
            assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==digest,f
        assert plan['seed']==42 and plan['groups']==['B0','B1','A1','A2']
        b['forecast_hours']=forecast/3600
        b['formal_enabled']=True
    if t>absolute-900: raise RuntimeError('Budget exhausted')
    if 'end' not in b['windows'][-1]:
        w=b['windows'][-1];w.update(end=t,end_utc=now(t))
    if Path('reports/P1_DATA_ENV.md').exists():b['stages']['P1']='frozen'
    b['windows'].append(dict(stage=stage,start=t,start_utc=now(t)))
    b['stages'][stage]='running'
    folder=Path('runs')/stage.lower()
    tag=mode+'_'+str(int(t));f=folder/(tag+'.log')
    stop=absolute-180
    if not formal:stop=min(stop,t+{'p2':2100,'p2lite':780,'p2len':2700}[mode])
    env=dict(os.environ,HF_HOME=str(R/'cache/hf'),HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',
        PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',OMP_NUM_THREADS='3',OPENBLAS_NUM_THREADS='1',
        MKL_NUM_THREADS='2',TOKENIZERS_PARALLELISM='false',TQDM_DISABLE='1',HF_HUB_DISABLE_PROGRESS_BARS='1',
        TRITON_CACHE_DIR=str(R/'cache/triton'),OPD_STOP=str(stop-90),OPD_RUN=tag)
    for key in list(env):
        if any(s in key.upper() for s in ('PASSWORD','CREDENTIAL','_TOKEN','API_KEY','SSH_AUTH','SECRET')): env.pop(key)
    entry={'p2':'smoke.py','p2lite':'kernels_check.py','p2len':'length_probe.py','p3':'formal.py'}[mode]
    cmd=['.runtime/bin/python','-u','scripts/'+entry]
    j=dict(stage=stage,probe=mode,devices=list(range(8)) if mode!='p2lite' else [0],start=t,start_utc=now(t),
           tag=tag,log=str(f),command=cmd,hard_stop_utc=now(stop),planned_device_upper_bound=True)
    b['jobs'].append(j)
    status=folder/'watchdog.json'
    last=[t,[]]
    window=[0.0]*8
    def refresh(state):
        u=time.time()
        used=sum(w.get('end',u)-w['start'] for w in b['windows'])
        jobs=sum((x.get('end',u)-x['start'])*len(x['devices']) for x in b['jobs'])
        stages={s:sum(w.get('end',u)-w['start'] for w in b['windows'] if w['stage']==s) for s in ('P0','P1','P2','P3')}
        b.update(used_wall_seconds=used,stage_wall_seconds=stages,updated_utc=now(u),alert_40h=u>=absolute-8*3600,
            remaining_seconds=max(0,absolute-u),hard_deadline_utc=now(absolute),reserved_gpu_hours_upper_bound=8*(u-b['windows'][0]['start'])/3600,
            job_gpu_hours_upper_bound=jobs/3600,accounting='Hard stop counts all time since first SSH, including pauses. Job hours upper-bound requested devices including launch and idle.')
        state_path=folder/'state.json'
        if state_path.exists():
            a=json.loads(state_path.read_text())
            if a.get('run')==tag:
                j['progress']=a
                if formal and 'remaining_estimate_s' in a:b['forecast_hours']=a['remaining_estimate_s']/3600
        if formal:
            a=j.get('progress',{})
            for dev in last[1]:window[dev]+=u-last[0]
            last[:]=[u,a.get('devices',[])]
            j['device_work_window_s_sampled']=[round(v,2) for v in window]
            j['device_work_gpu_h_sampled']=sum(window)/3600
            j['work_sampling']='15s sampling of device participation by operation, includes wait/CPU. Not hardware utilization. Use allocated hours for budget.'
            if a.get('phase')=='complete' and rc==0:b['stages']['P4']='reports_generated'
            if a.get('phase') in ('complete','results_ready'):b['stages']['P3']='completed'
        write(P,b);write(status,{'state':state,'updated_utc':now(u),'pid':os.getpid(),'job':j,'remaining_seconds':b['remaining_seconds']})
    rc=125;child=None
    refresh('launching')
    def cancel(*a):raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,cancel)
    try:
        with f.open('x') as log:
            child=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
            j['pid']=child.pid
            while child.poll() is None:
                refresh('running')
                if time.time()>=stop or time.time()-f.stat().st_mtime>1800:
                    j['reason']='deadline or no progress for 30 min';break
                try:child.wait(timeout=15)
                except subprocess.TimeoutExpired:pass
            if child.poll() is not None: rc=child.returncode
    finally:
        if child and child.poll() is None:
            os.killpg(child.pid,signal.SIGTERM)
            try:child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid,signal.SIGKILL);child.wait(timeout=30)
        end=time.time()
        j.update(end=end,end_utc=now(end),seconds=end-t,exit_code=rc)
        b['windows'][-1].update(end=end,end_utc=now(end))
        b['stages'][stage]='completed' if rc==0 and mode!='p2lite' else ('diagnostics' if rc==0 else 'stopped')
        if formal:b['formal_enabled']=False
        refresh(b['stages'][stage])
    return rc
if __name__=='__main__':sys.exit(main())
