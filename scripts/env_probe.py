"""P0 scripted probe only. This program accepts NO arbitrary code or user-supplied files."""
import os,sys,hashlib,resource,tempfile,shutil,subprocess,json,time,socket,errno
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
server=ROOT/'upstream/envs/data_analysis_env/server'
sys.path.insert(0,str(server.parent))
from server import sandbox, session, grader
from server.tasks import tool_output
def worker():
    import pandas as pd
    import io
    pd.read_csv(io.StringIO('x\n1\n'))
    import ctypes
    jail=Path(sys.argv[2])
    assert jail.parent==Path('/tmp') and jail.name.startswith('p0_dataagent_') and not jail.is_symlink()
    os.chroot(str(jail));os.chdir('/')
    os.setgroups([]);os.setresgid(61373,61373,61373);os.setresuid(61373,61373,61373)
    assert os.getresuid()==(61373,)*3 and os.getresgid()==(61373,)*3 and not os.getgroups()
    os.environ.clear()
    for key,limit in [('CPU',10),('AS',4*2**30),('FSIZE',0),('NPROC',1),('NOFILE',32),('CORE',0)]:
        resource.setrlimit(getattr(resource,'RLIMIT_'+key),(limit,limit))
    sandbox.set_non_dumpable()
    sandbox.block_sockets()
    try:socket.socket()
    except PermissionError:pass
    else:raise RuntimeError('network filter absent')
    assert os.listdir('/')==['bird.csv'] and not os.access('/bird.csv',os.W_OK) and not os.access('/',os.W_OK)
    assert not os.path.exists(str(ROOT)) and not os.path.exists('/proc') and not os.path.exists('/dev')
    s=session.PythonSession()
    replies=[]
    for code in ["import pandas as pd\ndf=pd.read_csv('/bird.csv')\ndf.shape","df['__no_such_field__']","len(df)"]:
        out,err,rc=s.run(code)
        replies.append((out.strip(),err.splitlines()[-1][:100] if err else '',rc))
    assert replies[0][0]=='(420, 12)' and replies[1][2]==1 and 'KeyError' in replies[1][1] and replies[2]==('420','',0),replies
    assert session.PythonSession().run("'df' in globals()")[0].strip()=='False'
    print(json.dumps(dict(uid=os.getuid(),isolated_root=True,socket_denied=True,reset=True,cells=replies,pandas=pd.__version__)))
if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='worker':
        worker()
    else:
        assert len(sys.argv)==1
        src=ROOT/'upstream/p0_fixture/bird.csv'
        assert hashlib.sha256(src.read_bytes()).hexdigest()=='9d029ba23d2eb3e278d6ae823cbc9f3bdaa1b3c45fe0ec9bb93562d44a5ec0b6'
        assert hashlib.sha256((server/'grader.py').read_bytes()).hexdigest()=='7b243bd731d18b4740ad1377ca59b6278dd2edae828208d3476f4594464a581e'
        t=time.monotonic()
        with tempfile.TemporaryDirectory(prefix='p0_dataagent_',dir='/tmp') as d:
            jail=Path(d);shutil.copyfile(src,jail/'bird.csv');(jail/'bird.csv').chmod(0o444);jail.chmod(0o555)
            res=subprocess.run([sys.executable,'-IB',str(Path(__file__).resolve()),'worker',d],env=dict(PATH='/usr/bin:/bin',LC_ALL='C.UTF-8',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),stdin=subprocess.DEVNULL,capture_output=True,text=True,timeout=20,close_fds=True)
            if res.returncode:raise RuntimeError(res.stderr[-1600:])
            rec=json.loads(res.stdout)
        assert not Path(d).exists()
        # Shape metadata checksum only. No dataset label or grade enters this probe.
        g=grader.grade('420',rec['cells'][-1][0],reward_mode='flexible',abs_tol=0,rel_tol=0)
        assert g.reward==1
        print(json.dumps(dict(**rec,elapsed_s=time.monotonic()-t,child_cpu_s=os.times().children_user+os.times().children_system,
             private_tmp_cleaned=True,synthetic_check=g.method,scope='fixed code only, official PythonSession, not a launchable model server')))
