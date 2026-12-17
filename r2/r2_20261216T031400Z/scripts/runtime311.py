#!/opt/dataagent-opd/.runtime/bin/python -B
"""R2-only Python launcher. Bind the missing Python interface to glibc's memfd_create.
Only the three frozen entry points below use this launcher. The sandbox keeps its own interpreter.
"""
import ctypes,os,sys,runpy
from pathlib import Path
from r2base import *
def compat():
    if hasattr(os,'memfd_create'):return
    create=ctypes.CDLL(None,use_errno=True).memfd_create
    create.argtypes=(ctypes.c_char_p,ctypes.c_uint)
    create.restype=ctypes.c_int
    def create_fd(name,flags=1):
        if name not in ('r2_snapshot','r2_save') or flags!=1:raise ValueError('bad checkpoint buffer')
        fd=create(os.fsencode(name),flags)
        if fd<0:
            err=ctypes.get_errno();raise OSError(err,os.strerror(err))
        assert not os.get_inheritable(fd)
        return fd
    os.MFD_CLOEXEC=1
    os.memfd_create=create_fd
def preflight():
    import torch,io
    from r2state import move_hash
    with os.fdopen(os.memfd_create('r2_save',os.MFD_CLOEXEC),'w+b') as a, os.fdopen(os.memfd_create('r2_snapshot',os.MFD_CLOEXEC),'w+b') as b:
        x={'t':torch.arange(65536,dtype=torch.float32)}
        torch.save(x,a);a.flush();a.seek(0)
        digest=move_hash(a,b);b.flush()
        assert sha('/proc/self/fd/'+str(b.fileno()))==digest
        assert torch.equal(x['t'],torch.load('/proc/self/fd/'+str(b.fileno()),map_location='cpu',mmap=True,weights_only=False)['t'])
    assert not torch.cuda.is_initialized()
    return digest
if __name__=='__main__':
    verify()
    assert sys.executable==PY or os.path.samefile(sys.executable,PY)
    file=Path(__file__).resolve()
    assert file==D/'scripts/runtime311.py'
    version=D/'control/runtime311.json'
    original=hasattr(os,'memfd_create')
    compat()
    if sys.argv[1:]==['check']:
        ident=preflight()
        record=dict(plan=H,run=D.name,sha256=sha(file),python=sys.version,python_executable=PY,native=original,
            binding='libc.memfd_create(name,MFD_CLOEXEC)',scope='R2 process-local checkpoint buffer, only training and eval workers. No changes to weights, loss, seeds, data or sandbox.',
            test='CPU torch save/stream/sha256/reopen/mmap/load/tensor equality',test_sha=ident)
        atomic(version,record,True)
        print('CPU verified',record)
    else:
        meta=read(version)
        assert meta['plan']==H and meta['sha256']==sha(file) and meta['python']==sys.version
        assert sys.argv[1:3]==['-B','-u']
        target=Path(sys.argv[3]).resolve()
        assert target.parent==file.parent and target.name in ['worker.py','control.py','watch.py']
        assert P['files'][str(target.relative_to(ROOT))]==sha(target)
        import r2base
        r2base.PY=str(file)
        append(D/'logs/runtime311.jsonl',dict(at=now(),pid=os.getpid(),argv=sys.argv[3:],plan=H,interpreter=PY,
              adapter=sha(file),amendment=sha(version)))
        sys.argv=sys.argv[3:]
        runpy.run_path(str(target),run_name='__main__')
