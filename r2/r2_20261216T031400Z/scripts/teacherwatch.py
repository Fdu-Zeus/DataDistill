"""Independent T0 monitor. Start from the R1 root, never write to the R2 student ledger."""
from r2base import *
import fcntl
import threading

T = D/'t0'
H2 = sha(T/'plan.json')
TP = read(T/'plan.json')
LOGS = T/'logs'
EVENTS = T/'watch_events.jsonl'
DEVICES = (1, 2, 6, 7)
COMMAND = [PY, '-B', '-u', str(D/'scripts/teacher.py'), 'run']
CUTOFF = end - 900
WARNING = origin['r1_start'] + 144000
IDLE = 1800
TICK = 6


def verify_t0():
    verify()
    assert __debug__ and not os.getenv('PYTHONOPTIMIZE')
    assert H2 == sha(T/'plan.json') == (T/'plan.sha256').read_text().strip()
    assert TP['parent_plan'] == H == sha(D/'plan.json')
    assert TP['run'] == D.name and TP['deadline'] == end
    assert origin['start'] <= now() and end <= min(origin['start']+126000, origin['r1_start']+172800)
    assert abs(WARNING-origin['warning']) < .01
    assert TP['teacher_devices'] == [[1,2],[6,7]] and TP['student_devices'] == [0]
    for k, v in TP['files'].items():
        assert sha(D/k) == v, k


def lock_ready():
    p = D/'final_lock.json'
    if not p.is_file():
        return None
    lock = read(p)
    assert lock == common() == read(D/'selection.json') and lock['plan'] == H
    assert lock['n'] in (704,720) and set(lock['groups']) == set(A)
    assert lock['hashes']['B0'] == p1['student_hash']
    for g in A:
        a = lock['groups'][g]
        assert a['plan'] == H and a['group'] == g and a['cursor'] == lock['n']
        assert not a['pending'] and lock['hashes'][g] and a['sha256']
    state = read(D/'state.json', {})
    if not state.get('phase','').startswith(('locked','start_eval','loading_eval','evaluate_',
                                             'finished_eval','exit_eval','start_diag','loading_diag',
                                             'finished_diag','exit_diag','evaluation_complete')):
        return None
    if set(state.get('devices',[])) - {0}:
        return None
    # The original controller uses absolute paths. Do not count unrelated jobs
    # and never signal anything found in /proc.
    worker = os.fsencode(D/'scripts/worker.py')
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit():
            continue
        try:
            argv = (entry/'cmdline').read_bytes().split(b'\0')
        except (ProcessLookupError, FileNotFoundError, PermissionError):
            continue
        if worker in argv:
            ix = argv.index(worker)
            if argv[ix+1:ix+2] not in ([b'eval'],[b'diag']):
                return None
    return dict(n=lock['n'], sha256=sha(p), phase=state['phase'], at=now())


def gpu_sample():
    try:
        r = subprocess.run(['nvidia-smi','--query-gpu=index,memory.used','--format=csv,noheader,nounits'],
                           check=True, capture_output=True, text=True, timeout=6)
        used = {}
        for line in r.stdout.splitlines():
            if ',' not in line:
                continue
            i, m = line.strip().split(',',1)
            if i.strip().isdigit() and int(i) in DEVICES:
                if int(i) in used:
                    raise ValueError('duplicate device')
                used[int(i)] = int(m)
        ready = set(used) == set(DEVICES) and all(0 <= n < 2048 for n in used.values())
        return dict(at=now(), used_mib=used, released=ready)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        return dict(at=now(), released=False, error=type(exc).__name__)


def timing(start, t):
    # Reconstruct all phase transitions, including those between two polls.
    # Use the worker's final frozen-check timestamp when a replica retires
    # before the next progress heartbeat, e.g. single-replica fallback.
    steps = [dict(at=start, group='T0', phase='launch', devices=[])]
    path = LOGS/'progress.jsonl'
    if path.exists():
        with path.open('rb') as f:
            for line in f:
                if not line.endswith(b'\n'):
                    break
                steps.append(json.loads(line))
    state = read(T/'state.json', {})
    if state and state['at'] > steps[-1]['at']:
        steps.append(state)
    retired = {}
    for first in (1,6):
        z = read(T/'control/initial'/('frozen%d.json'%first), {})
        if z:
            assert z['supplement'] == H2
            retired[first] = retired[first+1] = z['at']
    stages = {}
    v = [0.] * 8
    for e, nxt in zip(steps, steps[1:]+[{'at':t}]):
        assert e['group'] == 'T0' and set(e['devices']) <= set(DEVICES)
        a, b = max(start,e['at']), min(t,nxt['at'])
        s = stages.setdefault(e['phase'],dict(wall_s=0.,device_seconds=[0.]*8))
        s['wall_s'] += max(0., b-a)
        for i in set(e['devices']):
            dt = max(0., min(b,retired.get(i,b))-a)
            s['device_seconds'][i] += dt
            v[i] += dt
    for s in stages.values():
        s['work_gpu_h'] = sum(s['device_seconds'])/3600
    return dict(stages=stages, device_seconds=v, work_gpu_h=sum(v)/3600,
                seconds=max(0.,t-start), progress=steps[-1], retired_at=retired)


def terminate_group(child, sig):
    # Only this Popen's own session. Its leader remains unreaped until disarm.
    try:
        os.killpg(child.pid, sig)
    except ProcessLookupError:
        pass


class Guard:
    """A storage-independent hard stop, even when the polling thread blocks."""
    def __init__(self, cancel):
        self.cancel = cancel
        self.changed = time.monotonic()
        self.deadline = self.changed + max(0., CUTOFF-now())
        self.stop = threading.Event()
        self.reason = None
        self.key = None

    def activity(self, p):
        # teacher.py emits periodic progress heartbeats even if no task moves.
        # Only a phase, count, device change or replica log growth is progress.
        k = [p['phase'],p.get('complete'),p['devices']]
        for name in ('replica1.log','replica6.log'):
            f = LOGS/name
            k.append(f.stat().st_size if f.is_file() else 0)
        if k != self.key:
            self.changed = time.monotonic()
            self.key = k
        return max(0., time.monotonic()-self.changed)

    def arm(self, child):
        while not self.stop.wait(.4):
            left = min(CUTOFF-now(),self.deadline-time.monotonic())
            if left <= 20:
                self.reason = 'delivery_reserve'
            elif self.cancel:
                self.reason = self.cancel[-1]
            elif time.monotonic()-self.changed >= IDLE:
                self.reason = 'no_progress_1800s'
            if self.reason:
                terminate_group(child,signal.SIGTERM)
                if not self.stop.wait(max(0.,min(12.,left-4.))):
                    terminate_group(child,signal.SIGKILL)
                return


def main():
    lock = (T/'control/watch.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (T/'done.json').exists() or (T/'control/initial').exists() or read(T/'budget.json',{}).get('start'):
        raise RuntimeError('refuse T0 replay')
    verify_t0()
    cancel = []
    signal.signal(signal.SIGHUP,signal.SIG_IGN)
    for sig in (signal.SIGINT,signal.SIGTERM):
        signal.signal(sig, lambda s, frame: cancel.append(signal.Signals(s).name))
    guard = Guard(cancel)
    child = thread = None
    b = dict(group='T0',run=D.name,plan=H,supplement=H2,pid=os.getpid(),watch_start=now(),
             deadline=end,deadline_beijing=iso(end,8),cutoff=CUTOFF,cutoff_beijing=iso(CUTOFF,8),
             warning=WARNING,delivery_reserve_s=900,resource_extension_s=0,api_usd=0,
             command=COMMAND,start=None,end=None,child_pid=None,device_seconds=[0.]*8,
             work_gpu_h=0.,seconds=0.,stages={},progress=dict(phase='waiting',devices=[]),
             accounting='Elapsed device role time, including loading and waits, capped at final frozen check. '
                        'Concurrent within R2 allocation. Do not add elapsed wall or reserved hours to R2.',
             alerts=[],release_samples=[])

    def publish(status, reason=None):
        t = now()
        if b['start'] is not None:
            b.update(timing(b['start'],b['end'] or t))
            if b['end'] is None:
                b['inactive_s'] = guard.activity(b['progress'])
        b.update(at=t,status=status,reason=reason,utc=iso(t),beijing=iso(t,8),
                 remaining_s=max(0.,end-t),teacher_remaining_s=max(0.,CUTOFF-t),
                 cumulative_wall_s=t-origin['r1_start'],r2_wall_s=t-origin['start'],
                 alert_40h=t>=WARNING,disk_free_gib=round(shutil.disk_usage(T).free/2**30,2))
        for name, condition in [('cumulative_40h',t>=WARNING),('teacher_30min_left',CUTOFF-t<=1800),
                                ('low_disk',b['disk_free_gib']<35),('idle_20min',b.get('inactive_s',0)>=1200)]:
            if condition and name not in b['alerts']:
                b['alerts'].append(name)
                append(EVENTS,dict(at=t,event=name,remaining_s=end-t))
                info('T0 alert',name)
        atomic(T/'budget.json',b)
        atomic(T/'watchdog.json',{k:v for k,v in b.items() if k not in ('stages','command','accounting')})

    rc = 125
    try:
        publish('waiting','student_final_lock')
        while True:
            if cancel or min(CUTOFF-now(),guard.deadline-time.monotonic()) <= 60:
                b['reason'] = cancel[-1] if cancel else 'delivery_reserve'
                return 124
            anchor = lock_ready()
            if anchor:
                sample = gpu_sample()
                b['release_samples'] = (b['release_samples']+[sample])[-2:]
                b['student_lock'] = anchor
                if len(b['release_samples']) == 2 and all(s['released'] for s in b['release_samples']):
                    verify_t0()
                    check = lock_ready()
                    if check and check['sha256'] == anchor['sha256']:
                        break
            else:
                b['release_samples'] = []
            publish('waiting','gpu_release' if anchor else 'student_final_lock')
            time.sleep(TICK)
        with (LOGS/'control.log').open('ab',buffering=0) as out:
            if cancel or min(CUTOFF-now(),guard.deadline-time.monotonic()) <= 60:
                b['reason'] = cancel[-1] if cancel else 'delivery_reserve'
                return 124
            b['start'] = now()
            guard.changed = time.monotonic()
            child = subprocess.Popen(COMMAND,env=dict(env(),OPD_STOP=str(CUTOFF)),stdin=subprocess.DEVNULL,
                                     stdout=out,stderr=subprocess.STDOUT,start_new_session=True,cwd=ROOT)
            b['child_pid'] = child.pid
            thread = threading.Thread(target=guard.arm,args=(child,),daemon=True)
            thread.start()
            append(EVENTS,dict(at=b['start'],event='launch',pid=child.pid,student_lock=anchor,
                               release_samples=b['release_samples'],plan=H,supplement=H2))
            while os.waitid(os.P_PID,child.pid,os.WEXITED|os.WNOHANG|os.WNOWAIT) is None:
                publish('stopping' if guard.reason else 'running',guard.reason)
                if guard.reason and not thread.is_alive():
                    break
                for _ in range(2*TICK):
                    if os.waitid(os.P_PID,child.pid,os.WEXITED|os.WNOHANG|os.WNOWAIT) is not None:
                        break
                    time.sleep(.5)
    except BaseException as exc:
        b['reason'] = type(exc).__name__
        raise
    finally:
        guard.stop.set()
        if thread and thread.ident is not None:
            thread.join()
        if child is not None:
            terminate_group(child,signal.SIGKILL)
            code = child.wait(timeout=12)
            b.update(end=now(),child_returncode=code)
            rc = 124 if guard.reason else code
            if rc == 0 and not b['reason']:
                done = read(T/'done.json',{})
                if (done.get('group') == 'T0' and done.get('plan') == H and done.get('supplement') == H2
                        and done.get('test') == 85 and done.get('dev') in (0,38)
                        and done.get('weight_hash') == TP['teacher_hash'] and done.get('end',end) <= CUTOFF):
                    b.update(done_sha256=sha(T/'done.json'),test=done['test'],dev=done['dev'])
                else:
                    rc = 125
                    b['reason'] = 'missing_or_invalid_done'
            elif rc == 0:
                rc = 125
        status = 'completed' if rc == 0 else 'stopped'
        reason = guard.reason or b.get('reason') or ('done' if rc == 0 else 'child_failure')
        append(EVENTS,dict(at=now(),event=status,reason=reason,child_returncode=b.get('child_returncode')))
        publish(status,reason)
        info('T0',status,reason,'GPUh',b['work_gpu_h'])
    return rc


if __name__ == '__main__':
    sys.exit(main())
