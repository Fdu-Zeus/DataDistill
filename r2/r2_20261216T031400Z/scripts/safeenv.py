"""A Linux/x86_64, root-launched, fail-closed OpenEnv PythonSession per episode.

Never evaluate a cell in the trainer or grader. The subprocess receives no credentials,
model state, labels, grader or unrelated files. Its entire output, including status, is
untrusted observation data. Only a separate trusted grader decides correctness.
Use with Sandbox({basename: absolute_path_to_files_sha256}) as s: s.run(source).
"""
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import select
import signal
import stat
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[3]
_FILES = ROOT / "files"
_PYTHON = "/opt/conda/bin/python"
_SESSION_SHA = "92aff63be93be46e3b4b7f8b5bc6f0affc8c196be9cf07d3201469825fe415ad"
_MAX_INPUT_BYTES = 2 << 30
_MAX_CODE_BYTES = 131072
_MAX_FRAME = 32768
_CPU_S = 60
_AS_BYTES = 4 << 30
_TIMEOUT_S = 30
_OUTPUT_CHARS = 2000


def _stage(files, jail):
    """Copy, never link or mount. Only the caller's content-addressed regular files."""
    if not isinstance(files, dict) or not 1 <= len(files) <= 128:
        raise ValueError("expected 1..128 input files")
    folder = jail / "input"
    folder.mkdir(parents=True, mode=0o700)
    total = 0
    for name, source in files.items():
        if (not isinstance(name, str) or not name or name in (".", "..")
                or re.search(r"[/\\\x00-\x1f\x7f]", name)
                or len(os.fsencode(name)) > 255):
            raise ValueError("a task filename must be a safe basename")
        src = Path(source)
        if (src.parent != _FILES or not src.is_absolute()
                or not re.fullmatch(r"[0-9a-f]{64}", src.name)
                or _FILES.is_symlink()):
            raise ValueError("input must be a project files/<sha256> object")
        digest = hashlib.sha256()
        fd = os.open(src, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
        with os.fdopen(fd, "rb") as inp:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or total + info.st_size > _MAX_INPUT_BYTES:
                raise ValueError("non-regular or oversized task input")
            target = folder / name
            with target.open("xb") as dest:
                while chunk := inp.read(1 << 20):
                    total += len(chunk)
                    if total > _MAX_INPUT_BYTES:
                        raise ValueError("input copy limit exceeded")
                    digest.update(chunk)
                    dest.write(chunk)
            if digest.hexdigest() != src.name:
                raise ValueError("input SHA256 mismatch")
            target.chmod(0o444)
    folder.chmod(0o555)
    jail.chmod(0o555)


def _limit_syscalls(libc):
    # Linux seccomp_data offsets and classic BPF. ABI checked *before* nr.
    # https://docs.kernel.org/userspace-api/seccomp_filter.html
    # https://github.com/torvalds/linux/blob/master/arch/x86/entry/syscalls/syscall_64.tbl
    import ctypes as ct
    import errno
    import fcntl
    if os.uname().machine != "x86_64" or ct.sizeof(ct.c_void_p) != 8:
        raise RuntimeError("unsupported seccomp ABI")

    class Filter(ct.Structure):
        _fields_ = [("code", ct.c_ushort), ("jt", ct.c_ubyte),
                    ("jf", ct.c_ubyte), ("k", ct.c_uint32)]

    class Program(ct.Structure):
        _fields_ = [("length", ct.c_ushort), ("items", ct.POINTER(Filter))]

    allow = Filter(6, 0, 0, 0x7fff0000)
    deny = Filter(6, 0, 0, 0x00050000 | errno.EPERM)
    rules = [Filter(0x20, 0, 0, 4), Filter(0x15, 1, 0, 0xc000003e),
             Filter(6, 0, 0, 0x80000000), Filter(0x20, 0, 0, 0)]
    # Default EPERM also denies x32, exec, threads/process creation, IPC, sockets,
    # signal sends, ptrace, device ioctls, namespaces, io_uring and filesystem changes.
    for nr in (
        0, 3, 4, 5, 6, 8, 17, 21, 78, 79, 89, 217, 262, 267, 269, 332, 439,  # read/stat
        11, 12, 25, 28,  # munmap, brk, mremap, madvise
        13, 14, 15, 24, 35, 60, 228, 230, 231,  # signal handlers, yield, sleep, exit, clock
        39, 96, 97, 98, 102, 104, 107, 108, 110, 115, 118, 120, 186, 318,  # own info
    ):
        rules += [Filter(0x15, 0, 1, nr), allow]

    def arg(index):
        return Filter(0x20, 0, 0, 16 + 8 * index)

    def restricted(nr, body):
        rules.extend([Filter(0x15, 0, len(body), nr), *body])

    forbidden = (os.O_ACCMODE | os.O_CREAT | os.O_TRUNC | os.O_APPEND |
                 os.O_EXCL | (getattr(os, "O_TMPFILE", 0x410000) & ~os.O_DIRECTORY))
    for nr, flag_arg in ((2, 1), (257, 2)):  # open and openat
        restricted(nr, [arg(flag_arg), Filter(0x45, 0, 1, forbidden), deny, allow])
    restricted(1, [arg(0), Filter(0x15, 0, 1, 1), allow, deny])  # write to stdout pipe only
    restricted(9, [arg(2), Filter(0x45, 0, 1, 4), deny, arg(3),  # mmap non-exec, private
                   Filter(0x45, 0, 1, 1 | 0x2000 | 0x40000), deny, allow])
    restricted(10, [arg(2), Filter(0x45, 0, 1, 4), deny, allow])  # mprotect, no PROT_EXEC
    restricted(72, [arg(1), Filter(0x15, 0, 1, fcntl.F_GETFD), allow,
                    Filter(0x15, 0, 1, fcntl.F_SETFD), allow,
                    Filter(0x15, 0, 1, fcntl.F_GETFL), allow, deny])
    restricted(202, [arg(1), Filter(0x45, 0, 1, 128), allow, deny])  # private futex
    restricted(302, [arg(0), Filter(0x15, 0, 1, 0), allow, deny])  # own prlimit only
    rules.append(deny)
    array = (Filter * len(rules))(*rules)
    prog = Program(len(rules), array)
    # TSYNC must succeed on every thread. No fallback to audit hooks.
    if libc.syscall(317, 1, 1, ct.byref(prog)) != 0:
        raise RuntimeError(f"seccomp TSYNC failed, errno {ct.get_errno()}")


def _send(value):
    data = (json.dumps(value, ensure_ascii=True, separators=(",", ":")) + "\n").encode("ascii")
    if len(data) > _MAX_FRAME:
        raise RuntimeError("oversized worker response")
    while data:
        data = data[os.write(1, data):]


def _clip(out, err):
    # Same allocation of stdout/stderr space as OpenEnv server/tasks.py tool_output.
    cut, tail = "\n... (output truncated)", "(output truncated) ...\n"
    if len(err) > _OUTPUT_CHARS // 2:
        err = tail + err[-(_OUTPUT_CHARS // 2 - len(tail)):]
    room = _OUTPUT_CHARS - len(err) - 1
    if len(out) > room:
        out = out[:room - len(cut)] + cut
    return out, err


def _worker():
    """Only this fresh interpreter imports data libraries. No task code before READY."""
    import codecs, fcntl
    import ctypes as ct
    import errno
    import io
    import resource
    import socket
    import csv, decimal, fractions, statistics, itertools, collections, datetime, math, random
    import bz2, gzip, lzma, zipfile, unicodedata, calendar, string, pprint, copy, glob
    import contextlib, functools, operator, pathlib, textwrap, warnings, traceback
    jail = Path(sys.argv[2])
    uid, parent = map(int, sys.argv[3:5])
    if (os.geteuid() != 0 or jail.parent.parent != Path("/tmp")
            or not jail.parent.name.startswith("dataagent_") or jail.name != "jail"
            or jail.is_symlink() or jail.parent.is_symlink()
            or not 100000 <= uid < 2**31 - 1):
        raise RuntimeError("invalid sandbox bootstrap")
    session_file = ROOT / "upstream/envs/data_analysis_env/server/session.py"
    session_src = session_file.read_bytes()
    if hashlib.sha256(session_src).hexdigest() != _SESSION_SHA:
        raise RuntimeError("unrecognized OpenEnv PythonSession")
    session_ns = {"__name__": "openenv_session"}
    exec(compile(session_src, "<OpenEnv PythonSession>", "exec"), session_ns)
    session = session_ns["PythonSession"]()
    # Avoid Arrow worker pools and any lazy imports from the task directory.
    sys.modules["pyarrow"] = None
    import numpy as np
    import pandas as pd
    for encoding in ("utf-8-sig", "latin1", "cp1252", "gbk", "utf-16", "utf-32", "ascii"):
        codecs.lookup(encoding)
    df = pd.read_csv(io.StringIO("x,k\n1,a\n2,b\n"))
    df.groupby("k")["x"].sum()
    pd.read_json(io.StringIO('[{"x":1}]'))
    pd.to_datetime(["2020-01-01"])
    str(df)
    del df
    # R2: force lazy pandas modules and numeric kernels to initialize on
    # synthetic inputs, while the trusted single-threaded launcher still has
    # its normal import path. Never preload a task or a generated cell.
    sample = pd.DataFrame({"a": [1., 2., 3., 4.], "b": [5., 6., 7., 8.],
                           "k": ["a", "b", "a", "b"]})
    pd.crosstab(sample.k, sample.a)
    sample.pivot_table(index="k", values="a", aggfunc="mean")
    sample.groupby("k")["a"].sum()
    sample.merge(sample, on="a")
    sample.k.str.contains("a")
    sample.value_counts()
    sample.describe()
    sample.sort_values("a")
    pd.to_numeric(pd.Series(["1", "2"]))
    sample.info(buf=io.StringIO())
    sample.to_string()
    sample.a.corr(sample.b)
    sample[["a", "b"]].corr()
    np.polyfit(sample.a, sample.b, 1)
    # Exercise BLAS on an array large enough to avoid tiny-array shortcuts.
    warm = np.arange(65536, dtype=np.float64)
    np.dot(warm, warm)
    np.corrcoef(warm, warm)
    pd.Series(warm).corr(pd.Series(warm))
    del warm, sample
    libc = ct.CDLL(None, use_errno=True)
    if not stat.S_ISFIFO(os.fstat(0).st_mode) or not stat.S_ISFIFO(os.fstat(1).st_mode):
        raise RuntimeError("requires dedicated pipes")
    os.environ.clear()
    for i in os.listdir("/proc/self/fd"):
        if int(i) > 1:
            try:
                os.close(int(i))
            except OSError as exc:
                if exc.errno != errno.EBADF:
                    raise
    if len(os.listdir("/proc/self/task")) != 1:
        raise RuntimeError("worker preload spawned threads")
    os.chroot(jail)
    os.chdir("/input")
    os.setgroups([])
    os.setresgid(uid, uid, uid)
    os.setresuid(uid, uid, uid)
    if os.getresuid() != (uid,)*3 or os.getresgid() != (uid,)*3 or os.getgroups():
        raise RuntimeError("privilege drop failed")
    cap_header = (ct.c_uint * 2)(0x20080522, 0)
    caps = (ct.c_uint * 6)()
    if libc.capset(ct.byref(cap_header), ct.byref(caps)) != 0:
        raise RuntimeError("capability drop failed")
    if libc.capget(ct.byref(cap_header), ct.byref(caps)) != 0 or any(caps):
        raise RuntimeError("residual Linux capabilities")
    for key, limit in (("CPU", _CPU_S), ("AS", _AS_BYTES), ("FSIZE", 0),
                       ("CORE", 0), ("NPROC", 1), ("NOFILE", 32), ("MEMLOCK", 0)):
        resource.setrlimit(getattr(resource, "RLIMIT_" + key), (limit, limit))
    for op, val in ((4, 0), (1, signal.SIGKILL), (38, 1)):  # DUMPABLE, PDEATHSIG, NO_NEW_PRIVS
        if libc.prctl(op, int(val), 0, 0, 0) != 0:
            raise RuntimeError(f"prctl {op} failed")
    if os.getppid() != parent:
        raise RuntimeError("supervisor exited")
    sys.argv[:] = ["python"]
    sys.path.clear()
    _limit_syscalls(libc)
    if os.listdir("/") != ["input"] or os.access("/input", os.W_OK) or os.environ:
        raise RuntimeError("unexpected filesystem or environment")
    for attempt in (socket.socket, lambda: os.open("/input", os.O_WRONLY)):
        try:
            attempt()
        except OSError as exc:
            if exc.errno != errno.EPERM:
                raise
        else:
            raise RuntimeError("seccomp self-check failed")
    _send(["READY", uid, pd.__version__, np.__version__])
    while True:
        line = sys.stdin.buffer.readline(_MAX_CODE_BYTES * 6 + 128)
        if not line:
            os._exit(0)
        tag, code = json.loads(line)
        out, err, rc = session.run(code)
        _send([tag, *_clip(out, err), rc])


class Sandbox:
    """One process per episode. Read cpu_seconds after context exit for exact wait4 usage."""
    def __init__(self, files, *, timeout=_TIMEOUT_S):
        if not 0 < timeout <= _TIMEOUT_S:
            raise ValueError("invalid tool timeout")
        self.files, self.timeout = files, timeout
        self.uid = secrets.randbelow(2**31 - 1 - 100000) + 100000
        self.proc = self.tmp = None
        self.cpu_seconds = self.startup_seconds = 0.0
        self.peak_rss_kib = 0
        self.exit_status = self.last_failure = None

    def __enter__(self):
        if self.proc or self.tmp:
            raise RuntimeError("sandbox already active")
        if sys.platform != "linux" or os.geteuid() != 0:
            raise RuntimeError("sandbox requires a trusted Linux root launcher")
        start = time.monotonic()
        self.tmp = tempfile.TemporaryDirectory(dir="/tmp", prefix="dataagent_")
        try:
            jail = Path(self.tmp.name) / "jail"
            _stage(self.files, jail)
            env = dict(PATH="/usr/bin:/bin", LC_ALL="C.UTF-8", TZ="UTC", OMP_NUM_THREADS="1",
                       OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1",
                       VECLIB_MAXIMUM_THREADS="1", BLIS_NUM_THREADS="1")
            self.proc = subprocess.Popen(
                [_PYTHON, "-IB", str(Path(__file__).resolve()), "--worker", str(jail),
                 str(self.uid), str(os.getpid())], cwd="/", env=env, stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, close_fds=True,
                start_new_session=True, bufsize=0)
            os.set_blocking(self.proc.stdin.fileno(), False)
            os.set_blocking(self.proc.stdout.fileno(), False)
            response = self._read(time.monotonic() + 30)
            if response[:2] != ["READY", self.uid]:
                raise RuntimeError("worker bootstrap failed " + repr(response)[:400])
            self.pandas_version, self.numpy_version = response[2:]
            self.startup_seconds = time.monotonic() - start
            return self
        except BaseException:
            self.close()
            raise

    @staticmethod
    def _wait(fd, mode, deadline):
        waiter = select.poll()
        waiter.register(fd, mode)
        delay = deadline - time.monotonic()
        if delay <= 0 or not waiter.poll(max(1, int(delay * 1000))):
            raise TimeoutError("sandbox wall-clock limit exceeded")

    def _read(self, deadline):
        data = bytearray()
        fd = self.proc.stdout.fileno()
        while len(data) < _MAX_FRAME:
            self._wait(fd, select.POLLIN, deadline)
            part = os.read(fd, _MAX_FRAME - len(data))
            if not part:
                raise RuntimeError("sandbox exited before returning a response")
            data.extend(part)
            if b"\n" in part:
                if not data.endswith(b"\n") or data.count(b"\n") != 1:
                    raise RuntimeError("invalid response framing")
                response = json.loads(data.decode("ascii"))
                if type(response) is not list or len(response) != 4:
                    raise RuntimeError("malformed response")
                return response
        raise RuntimeError("oversized worker response")

    def run(self, code):
        if self.proc is None:
            raise RuntimeError("sandbox inactive")
        if not isinstance(code, str) or len(code.encode("utf-8")) > _MAX_CODE_BYTES:
            raise RuntimeError("invalid or oversized cell")
        deadline = time.monotonic() + self.timeout
        tag = secrets.token_hex(16)
        payload = memoryview((json.dumps([tag, code]) + "\n").encode("ascii"))
        try:
            fd = self.proc.stdin.fileno()
            while payload:
                self._wait(fd, select.POLLOUT, deadline)
                payload = payload[os.write(fd, payload):]
            reply_tag, out, err, rc = self._read(deadline)
            if (reply_tag != tag or type(out) is not str or type(err) is not str
                    or type(rc) is not int or rc not in (0, 1)
                    or len(out) + len(err) >= _OUTPUT_CHARS):
                raise RuntimeError("invalid sandbox reply")
            # No surrogate escapes in observations sent to a model tokenizer.
            return (out.encode("utf8", "replace").decode(), err.encode("utf8", "replace").decode(), rc)
        except Exception as exc:
            pid = self.proc.pid
            self.close()
            # Supervisor log only. Never serialize exceptions, source, task
            # values or answers. -9 may reflect cleanup rather than OOM.
            self.last_failure = dict(at=time.time(), pid=pid,
                                     error_class=type(exc).__name__,
                                     exit_status=self.exit_status,
                                     cpu_s=self.cpu_seconds, rss_kib=self.peak_rss_kib)
            print("sandbox_failure", json.dumps(self.last_failure), file=sys.stderr, flush=True)
            if isinstance(exc, TimeoutError) or self.cpu_seconds >= _CPU_S - 0.1:
                raise TimeoutError("sandbox exceeded wall-clock or CPU budget") from exc
            raise RuntimeError("sandbox failed or returned invalid output") from exc

    def close(self):
        proc, self.proc = self.proc, None
        try:
            if proc is not None:
                # Only this supervisor owns and reaps this process. No model-created
                # child can exist because fork, clone and exec all fail in seccomp.
                try:
                    os.kill(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                _, status, usage = os.wait4(proc.pid, 0)
                proc.returncode = os.waitstatus_to_exitcode(status)
                self.exit_status = proc.returncode
                self.cpu_seconds = usage.ru_utime + usage.ru_stime
                self.peak_rss_kib = usage.ru_maxrss
                proc.stdin.close()
                proc.stdout.close()
        finally:
            if self.tmp is not None:
                self.tmp.cleanup()
                self.tmp = None

    def __exit__(self, *exc):
        self.close()


if __name__ == "__main__":
    if len(sys.argv) != 5 or sys.argv[1] != "--worker":
        raise SystemExit("Import Sandbox from safeenv")
    try:
        _worker()
    except BaseException as exc:
        try:
            _send(["ERROR", type(exc).__name__, str(exc)[:320], 1])
        finally:
            os._exit(1)
