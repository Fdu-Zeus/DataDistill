"""Run only the versioned OpenEnv grader. Preload before a read-only chroot. No generated code here."""
import os,sys,hashlib,json,resource,socket
from pathlib import Path
p=Path(__file__).resolve().parents[1]/'upstream/envs/data_analysis_env/server'
assert hashlib.sha256((p/'grader.py').read_bytes()).hexdigest()=='7b243bd731d18b4740ad1377ca59b6278dd2edae828208d3476f4594464a581e'
sys.path.insert(0,str(p.parent))
from server import grader,sandbox
from math_verify import parse,verify
import ctypes,platform,errno,ctypes.util
import sympy
def main():
    assert os.geteuid()==0
    assert verify(parse('1'),parse('1'),timeout_seconds=5) or grader.grade('1','1').reward==1
    os.chroot(os.getcwd());os.chdir('/')
    os.setgroups([]);os.setgid(60682);os.setuid(60682);os.environ.clear()
    for k,v in [('CPU',12),('AS',2**30),('NOFILE',32),('NPROC',1),('FSIZE',0),('CORE',0)]:resource.setrlimit(getattr(resource,'RLIMIT_'+k),(v,v))
    sandbox.set_non_dumpable();sandbox.block_sockets()
    assert not os.access('/',os.W_OK) and os.listdir('/')==[]
    task=json.loads(sys.stdin.buffer.read(65536))
    r=grader.grade(task['gold'],task['candidate'],abs_tol=task['atol'],rel_tol=task['rtol'],reward_mode=task['reward_mode'])
    print(json.dumps({'success':r.reward==1.0,'grade_method':r.method}))
if __name__=='__main__':main()
