"""R2-only watchdog. Launch from the project root with python -B -u .../watch.py."""
from r2base import *
import fcntl
import threading

LOGS = D / "logs"
LEDGER = D / "runtime_budget.json"
EVENTS = D / "watchdog_events.jsonl"
STATUS = D / "watchdog.json"
STATE = D / "state.json"
COMMAND = [PY, "-B", "-u", str(D / "scripts/control.py")]
TICK = 8
INACTIVE = 1800
WARNING = origin["r1_start"] + 40 * 3600
GIB = 1024 ** 3


def dates(t):
    return {"epoch": t, "utc": iso(t), "beijing": iso(t, 8)}


def probe_cost():
    path = D / "control/probe_result.json"
    if not path.is_file():
        return {"recorded": False, "work_gpu_h": 0., "device_seconds": [0.] * 8}
    p = read(path)
    v = [0.] * 8
    runs = []
    for kind, z in [("serial", p["serial"])] + [("parallel", q) for q in p["parallel"]]:
        f = z["first"]
        assert f in (1, 6) and p["start"] <= z["start"] <= z["end"] <= p["end"]
        dt = z["end"] - z["start"]
        assert abs(dt - z["seconds"]) < .01
        v[f] += dt
        v[f+1] += dt
        runs.append(dict(mode=kind, devices=[f, f+1], start=dates(z["start"]),
                         end=dates(z["end"]), seconds=dt, setup_s=z["setup"]))
    elapsed = p["end"] - p["start"]
    return dict(recorded=True, source_sha256=sha(path), accept=p["accept"], start=dates(p["start"]),
                end=dates(p["end"]), seconds=elapsed, jobs=runs, device_seconds=v,
                work_gpu_h=sum(v)/3600, four_device_envelope_gpu_h=4*elapsed/3600,
                note="Work covers actual serial/parallel inference intervals. Four-device envelope includes setup and waiting.")


class Activity:
    """Monitor application log changes only. Watchdog writes never reset the idle timer."""
    def __init__(self):
        import re
        self.changed = time.monotonic()
        self.files = {}
        self.matches = {k: re.compile(v, re.I) for k, v in {
            "hami": rb"HAMI-core.{0,160}(?:OOM|error|usage=-)",
            "oom": rb"CUDA out of memory|OutOfMemoryError",
            "nonfinite": rb"\b(?:nan|inf)\b|invalid gradient norm|non[- ]?finite",
            "storage": rb"No space left on device|Disk quota exceeded",
            "worker": rb"sandbox_failure "}.items()}
        self.counts = collections.Counter()
        self.scan(initial=True)

    def scan(self, initial=False):
        for p in LOGS.iterdir():
            if (p.suffix not in (".log", ".jsonl") or not p.is_file() or p.is_symlink()
                    or p.name.startswith(("watch", "guard"))):
                continue
            s = p.stat()
            old = self.files.get(p.name)
            current = (s.st_ino, s.st_size, s.st_mtime_ns)
            if old == current:
                continue
            self.files[p.name] = current
            if initial:
                continue
            self.changed = time.monotonic()
            if p.suffix != ".log":
                continue
            pos = old[1] if old and old[0] == current[0] and old[1] <= s.st_size else 0
            with p.open("rb") as stream:
                stream.seek(max(0, pos, s.st_size - (1 << 20)))
                tail = stream.read(1 << 20)
            for k, pattern in self.matches.items():
                n = len(pattern.findall(tail))
                if n:
                    self.counts[k] += n
                    append(EVENTS, dict(at=now(), event="log_signal", file=p.name, signal=k, hits=n))
        return time.monotonic()-self.changed


class Timing:
    """Read committed progress transitions and use state.json as the live snapshot."""
    def __init__(self, t):
        self.start = self.last = t
        self.progress = LOGS / "progress.jsonl"
        self.offset = self.progress.stat().st_size if self.progress.exists() else 0
        self.event = dict(at=t, group="control", phase="launch", devices=[])
        self.phases = {}
        self.v = [0.] * 8

    def add(self, t, phases, v):
        e = self.event
        key = str(e["group"]) + "/" + str(e["phase"])
        r = phases.setdefault(key, dict(wall_s=0., device_seconds=[0.] * 8))
        dt = max(0., t-self.last)
        r["wall_s"] += dt
        for dev in set(e["devices"]):
            assert type(dev) is int and 0 <= dev < 8
            r["device_seconds"][dev] += dt
            v[dev] += dt

    def snapshot(self, t):
        pending = []
        if self.progress.is_file():
            with self.progress.open("rb") as f:
                f.seek(self.offset)
                for line in f:
                    if not line.endswith(b"\n"):
                        break
                    pending.append(json.loads(line))
                    self.offset += len(line)
        if STATE.is_file():
            pending.append(read(STATE))
        for e in sorted(pending, key=lambda x:x["at"]):
            if e["at"] < self.last or e["at"] < self.start:
                continue
            self.add(e["at"], self.phases, self.v)
            self.last = e["at"]
            self.event = e
        # Do not finalize the current interval during sampling. A subsequent
        # batch may include the intermediate transitions between two polls.
        phase = {k:dict(wall_s=q["wall_s"],device_seconds=q["device_seconds"].copy())
                 for k,q in self.phases.items()}
        v = self.v.copy()
        self.add(t, phase, v)
        for q in phase.values():
            q["work_gpu_h"] = sum(q["device_seconds"])/3600
        return dict(progress=self.event, stages=phase, device_seconds=v,
                    work_gpu_h=sum(v)/3600, seconds=max(0.,t-self.start))


class Cutoff:
    """No storage access on this thread. Keep group leader unreaped until disarmed."""
    def __init__(self, child, idle):
        self.child = child
        self.idle = idle
        self.reason = None
        self.stopped = threading.Event()
        self.done = threading.Event()
        self.when = time.monotonic() + max(0., end-now())
        self.thread = threading.Thread(target=self.arm, name="r2-cutoff", daemon=True)
        self.thread.start()

    def kill(self, sig):
        # Only the group created by this exact Popen. Its unreaped leader
        # prevents pid reuse even when control exited before its own workers.
        try:
            os.killpg(self.child.pid, sig)
        except ProcessLookupError:
            pass

    def arm(self):
        while not self.done.wait(.5):
            left = min(end-now(), self.when-time.monotonic())
            if left <= 25:
                self.reason = "deadline"
            elif time.monotonic()-self.idle.changed >= INACTIVE:
                self.reason = "no_activity_1800s"
            if self.reason:
                self.stopped.set()
                self.kill(signal.SIGTERM)
                if not self.done.wait(max(0., min(15., left-5))):
                    self.kill(signal.SIGKILL)
                return

    def finalize(self):
        self.done.set()
        self.thread.join()
        # Kill any uncollected descendants still in the owned process group.
        self.kill(signal.SIGKILL)
        return self.child.wait(timeout=15)


def exited(child):
    return os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None


def main():
    if not __debug__ or os.getenv("PYTHONOPTIMIZE"):
        raise RuntimeError("assertions required")
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    lock = (D / ".watch.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert abs(origin["warning"]-WARNING) < .01
    assert origin["start"] <= now() < end <= min(origin["start"]+126000, origin["r1_start"]+172800)
    b = read(LEDGER)
    assert all(b[k] == v for k,v in origin.items()), "origin changed"
    jobs = b.setdefault("watch_jobs", [])
    assert all("end" in j and j["plan"] == H for j in jobs), "reconcile prior watch job first"
    if jobs and jobs[-1].get("exit_code") == 0:
        raise RuntimeError("control already exited successfully")
    verify()
    LOGS.mkdir(exist_ok=True)
    assert (D / "scripts/control.py").is_file()
    probe = probe_cost()
    b["probe"] = probe
    idle = Activity()
    t = now()
    assert t < end-300, "too close to cutoff"
    tmr = Timing(t)
    j = dict(plan=H, start=t, start_utc=iso(t), start_beijing=iso(t,8),
             watchdog_pid=os.getpid(), command=COMMAND, control_log="logs/control.log")
    jobs.append(j)
    b.update(watch_run=D.name, deadline_times=dates(end), r2_start_times=dates(origin["start"]),
             cumulative_warning_times=dates(WARNING), r2_hard_gpu_hours=280,
             work_time_definition="Elapsed time by declared device role, including CPU/IO waits. Not kernel utilization. Reserved hours charge all elapsed R2 time at eight devices, including probes and pauses.")
    def refresh(status, u, silence):
        j.update(tmr.snapshot(u))
        du = shutil.disk_usage(D)
        spent = max(0., u-origin["start"])
        remaining = max(0., end-u)
        warning = u >= WARNING
        if warning and "warning_announced" not in b:
            b["warning_announced"] = dates(u)
            append(EVENTS, dict(at=u, event="cumulative_40h", remaining_s=remaining))
            info("cumulative 40-hour warning", iso(u,8), remaining)
        all_devices = [sum(a["device_seconds"][i] for a in jobs) for i in range(8)]
        total_device_s = [p+v for p,v in zip(probe["device_seconds"],all_devices)]
        b.update(watch_status=status, updated_utc=iso(u), updated_beijing=iso(u,8),
                 used_wall_seconds=spent, remaining_seconds=remaining, alert_40h=warning,
                 cumulative_wall_seconds=u-origin["r1_start"], reserved_gpu_hours_upper_bound=8*spent/3600,
                 controller_device_seconds=all_devices, controller_gpu_h=sum(all_devices)/3600,
                 device_seconds_including_probe=total_device_s, work_gpu_h_including_probe=sum(total_device_s)/3600,
                 disk_free_bytes=du.free, disk_free_gib=round(du.free/GIB,2),
                 disk_below_checkpoint_headroom=du.free<35*GIB)
        j.update(log_inactive_s=round(silence,2), log_signals=dict(idle.counts),
                 min_disk_free_bytes=min(j.get("min_disk_free_bytes",du.free),du.free))
        forecast = D / "control/forecast.json"
        if forecast.is_file():
            f = read(forecast)
            b["last_forecast"] = dict(at=forecast.stat().st_mtime, common=f.get("common"),
                                      cursors=f.get("cursors"), options=f.get("options",[]))
        atomic(LEDGER,b)
        atomic(STATUS, dict(state=status,pid=os.getpid(),job=j,updated_utc=iso(u),updated_beijing=iso(u,8),
                            deadline=dates(end),alert_40h=warning,remaining_seconds=remaining,
                            disk_free_gib=b["disk_free_gib"],progress=j["progress"],
                            reserved_gpu_hours_upper_bound=b["reserved_gpu_hours_upper_bound"],
                            work_gpu_h_including_probe=b["work_gpu_h_including_probe"]))

    ctrl = child = None
    rc = 125
    cancel = []
    def ask_stop(sig, _frame):
        cancel.append(signal.Signals(sig).name)
        if ctrl is not None:
            ctrl.reason = cancel[-1]
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, ask_stop)
    refresh("launching", t, 0)
    append(EVENTS, dict(at=t, event="launch", job=len(jobs), plan=H, pid=os.getpid()))
    try:
        with (LOGS / "control.log").open("ab", buffering=0) as f:
            if cancel or now() >= end-300:
                raise RuntimeError("launch cancelled or out of budget")
            child = subprocess.Popen(COMMAND, stdin=subprocess.DEVNULL, stdout=f,
                                     stderr=subprocess.STDOUT, env=env(), start_new_session=True)
            j["pid"] = child.pid
            ctrl = Cutoff(child, idle)
            if cancel:
                ctrl.reason = cancel[-1]
            while not exited(child):
                silence = idle.scan()
                refresh("stopping" if ctrl.reason else "running", now(), silence)
                if ctrl.stopped.is_set() and not ctrl.thread.is_alive():
                    break
                for _ in range(2*TICK):
                    if exited(child) or ctrl.stopped.is_set() and not ctrl.thread.is_alive():
                        break
                    time.sleep(.5)
    except BaseException as exc:
        j["watch_exception"] = type(exc).__name__
        raise
    finally:
        if ctrl is not None:
            code = ctrl.finalize()
            j["child_returncode"] = code
            j["stop_reason"] = ctrl.reason or j.get("watch_exception") or "control_exit"
            rc = 124 if ctrl.reason else (125 if "watch_exception" in j else code)
        elif child is not None:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait(timeout=15)
        u = now()
        j.update(end=u,end_utc=iso(u),end_beijing=iso(u,8),exit_code=rc)
        refresh("completed" if rc == 0 else "stopped", u, idle.scan())
        append(EVENTS, dict(at=u, event="control_exit", job=len(jobs), exit_code=rc,
                            reason=j.get("stop_reason", "launch_failure")))
    return rc


if __name__ == "__main__":
    sys.exit(main())
