"""Run as root on target Linux only. Fixed synthetic cases, no task labels or model code."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import safeenv


def check(condition, detail="sandbox assertion failed"):
    if not condition:
        raise AssertionError(detail)


def put(root, data):
    path = root / hashlib.sha256(data).hexdigest()
    path.write_bytes(data)
    return path


def passed(s, code, expected=None):
    out, err, rc = s.run(code)
    check(rc == 0, (code, out, err, rc))
    if expected is not None:
        check(out.strip() == expected, (out, err, rc, expected))
    return out


def denied(s, code):
    out, err, rc = s.run(code)
    check(rc == 1 and "PermissionError" in err, (code, out, err, rc))


def test(root):
    # Test-only trusted object directory. No switch on the production Sandbox API.
    safeenv._FILES = root
    csv = put(root, b"x,k\n1,a\n2,b\n3,b\n")
    b = put(root, b'{"x":{"0":7}}\n')
    tsv = put(root, b"z\tq\n9\t7\n")
    inputs = {"a.csv": csv, "table.tsv": tsv, "sample.json": b}
    other = {"other.csv": put(root, b"private\n5\n")}
    fake = root / ("0" * 64)
    fake.write_bytes(b"wrong hash")
    link = root / ("1" * 64)
    link.symlink_to(csv)
    for bad in ({"../escape": csv}, {"/tmp/f": csv}, {"f": root / ".." / "random"},
                {"f": fake}, {"f": link}, {}):
        try:
            with safeenv.Sandbox(bad):
                raise AssertionError("bad file accepted")
        except (ValueError, OSError):
            pass

    start = time.monotonic()
    with safeenv.Sandbox(inputs) as s:
        first = Path(s.tmp.name)
        passed(s, "import os, sys, socket, resource, time\n"
               "assert os.getcwd() == '/input' and os.listdir('/') == ['input']\n"
               "assert not os.environ and not os.getgroups() and os.geteuid() != 0\n"
               "assert os.getresuid() == (os.getuid(),)*3 and os.getgid() == os.getuid()\n"
               "assert not set(['/proc','/dev','/sys','/root','/etc','/tmp']) & set(os.listdir('/'))\n"
               "assert all(not os.path.exists(d) for d in ('/proc','/dev','/etc','/root','/tmp'))\n"
               "assert not os.path.exists('../../etc/passwd') and not os.access('a.csv', os.W_OK)\n"
               "for fd in range(2,32):\n"
               "    try: os.fstat(fd)\n"
               "    except OSError: continue\n"
               "    raise AssertionError('inherited file descriptor')\n"
               "for k,n in [('CPU',60),('AS',4<<30),('FSIZE',0),('NPROC',1),('NOFILE',32),('CORE',0)]:\n"
               "    assert resource.getrlimit(getattr(resource,'RLIMIT_'+k)) == (n,n)\n"
               "sorted(os.listdir('.'))", "['a.csv', 'sample.json', 'table.tsv']")
        passed(s, "import pandas as pd, numpy as np\n"
               "df=pd.read_csv('/input/a.csv')\n"
               "assert pd.read_csv('table.tsv',sep='\\t').iloc[0,0]==9\n"
               "assert pd.read_json('sample.json').iloc[0,0]==7\n"
               "int(df.groupby('k')['x'].sum()['b'])", "5")
        out, err, rc = s.run("df['missing']")
        check(rc == 1 and "KeyError" in err)
        passed(s, "int(np.sum(df.x))", "6")
        check(s.run("exit(")[2] == 1)
        for code in ("socket.socket()", "os.kill(os.getpid(), 0)", "os.pipe()",
                     "os.execv('/bin/false',['false'])", "open('a.csv','w')",
                     "open('/new','w')", "os.unlink('a.csv')", "os.mkdir('dir')",
                     "os.chmod('a.csv',0o777)", "os.symlink('a.csv','x')",
                     "pid=os.fork()\nif pid==0: os._exit(1)"):
            denied(s, code)
        # OpenEnv itself caps exception text at 2000 characters before the tool-level 1000-char tail.
        out, err, rc = s.run("print('a'*5000)\nraise ValueError('b'*1400+'end')")
        check(len(out) + len(err) + 1 <= 2000 and "truncated" in out and
              "truncated" in err and err.endswith("end") and rc == 1)
        with safeenv.Sandbox(other) as other_s:
            second = Path(other_s.tmp.name)
            check(s.uid != other_s.uid)
            passed(other_s, "import os\nsorted(os.listdir('.'))", "['other.csv']")
            passed(other_s, "'df' in globals()", "False")
            check(other_s.run("open('a.csv')")[2] == 1)
            check(s.run("open('other.csv')")[2] == 1)
            passed(s, "int(df.x.sum())", "6")
        check(not second.exists())
    check(not first.exists() and s.cpu_seconds > 0 and s.peak_rss_kib > 0)
    with safeenv.Sandbox(inputs, timeout=0.25) as fresh:
        third = Path(fresh.tmp.name)
        passed(fresh, "'df' in globals()", "False")
        try:
            fresh.run("import time\ntime.sleep(10)")
        except TimeoutError:
            check(fresh.proc is None and not third.exists())
        else:
            raise AssertionError("timeout failed")
    with safeenv.Sandbox(inputs) as crashed:
        fourth = Path(crashed.tmp.name)
        try:
            crashed.run("import os\nos._exit(7)")
        except RuntimeError:
            check(crashed.proc is None and not fourth.exists())
        else:
            raise AssertionError("crash not detected")
    sessions = [s, other_s, fresh, crashed]
    return dict(ok=True, platform=os.uname().machine, pandas=s.pandas_version,
                numpy=s.numpy_version, synthetic_only=True, persistent_recovery=True,
                concurrent_workers=2, file_guards=True, io_cap=2000, uid_separation=True,
                socket_fork_exec_ipc_writes_denied=True, limits_checked=True,
                timeout=True, crash=True, reset=True, cleanup=True, sessions=len(sessions),
                startup_seconds=[round(w.startup_seconds, 4) for w in sessions],
                cpu_seconds=sum(w.cpu_seconds for w in sessions),
                max_process_rss_kib=max(w.peak_rss_kib for w in sessions),
                wall_seconds=time.monotonic()-start)


if __name__ == "__main__":
    if os.geteuid() != 0:
        raise RuntimeError("requires Linux root launcher")
    original = safeenv._FILES
    try:
        with tempfile.TemporaryDirectory(prefix="dataagent_fixture_", dir="/tmp") as tmp:
            result = test(Path(tmp))
    finally:
        safeenv._FILES = original
    check(not Path(tmp).exists())
    print(json.dumps(result, sort_keys=True))
