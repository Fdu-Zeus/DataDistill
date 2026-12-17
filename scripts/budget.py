"""Serialized P0 resource guard. Use only for bounded diagnostic scripts."""
import argparse, datetime as dt, fcntl, json, os, pathlib, signal, subprocess, sys, time
ROOT=pathlib.Path(__file__).resolve().parent.parent
os.chdir(ROOT)
p=pathlib.Path('runtime_budget.json')
def utc(t): return dt.datetime.fromtimestamp(t,dt.timezone.utc).isoformat()
def save(b):
    t=time.time()
    used=sum(x.get('end',t)-x['start'] for x in b['windows'])
    counted=sum((x.get('end',t)-x['start'])*len(x['devices']) for x in b['jobs'])
    b.update(updated_utc=utc(t),used_wall_seconds=round(used,3),remaining_seconds=max(0,round(48*3600-used,3)),
             reserved_gpu_hours_upper_bound=8*used/3600,job_gpu_hours_upper_bound=counted/3600,
             alert_40h=used>=40*3600,stage_wall_seconds={'P0':round(used,3)})
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(b,indent=2)+'\n');os.replace(tmp,p)
    return min(b['remaining_seconds'],(384*3600-8*used)/8)
def run():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['show','open','close','nccl','student','teacher','together'])
    parser.add_argument('--python',default='.runtime/bin/python')
    a=parser.parse_args()
    start=dt.datetime.fromisoformat("2026-12-15T15:31:04+00:00").timestamp()
    b=json.loads(p.read_text()) if p.exists() else dict(hard_wall_hours=48,warning_hours=40,hard_gpu_hours=384,
        windows=[dict(stage='P0',start=start,start_utc=utc(start))],jobs=[],forecast_hours=None,
        stages={'P0':'audit','P1':'not_started','P2':'not_started','P3':'requires_approval','P4':'not_started'},
        api_usd=0,paid_api_enabled=False,formal_enabled=False,
        accounting='All elapsed audit window time charged at eight allocated devices, even CPU/download. Individual jobs include launch overhead. No other stages enabled.')
    if any('end' not in j for j in b['jobs']):raise SystemExit('Unreconciled job. Refusing to launch.')
    if a.action=='open' and 'end' in b['windows'][-1]:
        t=time.time()
        b['windows'].append(dict(stage='P0',start=t,start_utc=utc(t))); b['stages']['P0']='audit'
    if a.action=='close' and 'end' not in b['windows'][-1]:
        t=time.time();b['windows'][-1].update(end=t,end_utc=utc(t));b['stages']['P0']='paused'
    remaining=save(b)
    print('remaining_s',remaining,'alert',b['alert_40h'],flush=True)
    if a.action in ('show','open','close'):return 0
    if 'end' in b['windows'][-1] or b['alert_40h'] or remaining<360:raise SystemExit('No active audit window or insufficient budget')
    import socket
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0)); port=str(sock.getsockname()[1])
    configs={'nccl':(list(range(8)),330,['-m','torch.distributed.run','--master-addr=127.0.0.1','--master-port='+port,'--nproc-per-node=8','scripts/nccl_probe.py']),
        'student':([0],240,['scripts/model_probe.py','2B']),
        'teacher':([1,2],300,['scripts/model_probe.py','9B']),
        'together':([0,1,2],300,['scripts/model_probe.py','both'])}
    devices,limit,args=configs[a.action]
    cmd=[a.python]+args
    t=time.time();job=dict(stage='P0',probe=a.action,devices=devices,start=t,start_utc=utc(t),command=cmd,limit_seconds=limit)
    b['jobs'].append(job);save(b)
    env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',TOKENIZERS_PARALLELISM='false',PYTHONUNBUFFERED='1',HF_HOME=str(ROOT/'cache'/'hf'),TRITON_CACHE_DIR=str(ROOT/'cache'/'triton'))
    # Never override the vGPU runtime's CUDA_VISIBLE_DEVICES. Probes explicitly address logical indices.
    proc=None;rc=125
    def stop(*_):raise KeyboardInterrupt
    for sig in [signal.SIGHUP,signal.SIGTERM]:signal.signal(sig,stop)
    try:
        proc=subprocess.Popen(['timeout','-k','8s',str(limit)]+cmd,env=env,start_new_session=True)
        rc=proc.wait(timeout=limit+15)
    finally:
        if proc and proc.poll() is None:
            os.killpg(proc.pid,signal.SIGKILL);proc.wait()
        t=time.time();job.update(end=t,end_utc=utc(t),exit_code=rc,seconds=t-job['start'])
        save(b)
    return rc
if __name__=='__main__':
    with open('.budget.lock','a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        sys.exit(run())
