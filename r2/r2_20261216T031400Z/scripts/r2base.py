"""R2 common contract. Paths are anchored inside the authorized project."""
from pathlib import Path
import sys,os,json,hashlib,time,datetime,math,shutil,statistics,subprocess,collections,uuid,signal
D=Path(__file__).resolve().parents[1]
ROOT=D.parents[1]
assert ROOT==Path.cwd() and D.parent.name=='r2' and __debug__ and D.name.startswith('r2_')
os.umask(0o077)
sys.path.insert(0,str(ROOT/'scripts'))
sys.path.insert(0,str(D/'scripts'))
OLD='p3_1797356122'
R1=ROOT/'runs/p3'/OLD
H1='ec61cc3b6e9a2251b6e4e65e023a72aef267b3a78f554798b705c7b8c36010ef'
A=['B1','A1','A2'];GROUPS=['B0']+A
PY=str(ROOT/'.runtime/bin/python')
def sha(f):
    with open(f,'rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def read(p,default=None):
    p=Path(p)
    if not p.is_file() and default is not None:return default
    return json.loads(p.read_bytes())
def lines(p):
    if not p.exists():return []
    with p.open('rb') as f:return [json.loads(l) for l in f if l.strip()]
def atomic(p,v,once=False):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.'+str(os.getpid())+'.tmp')
    with tmp.open('w') as f:
        json.dump(v,f,indent=1,ensure_ascii=False,allow_nan=False)
        f.flush();os.fsync(f.fileno())
    if once and p.exists():
        assert read(p)==v,p
        tmp.unlink()
    else:os.replace(tmp,p)
def append(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('ab') as f:
        f.write((json.dumps(v,ensure_ascii=False,allow_nan=False)+'\n').encode());f.flush();os.fsync(f.fileno())
def iso(t,h=0):return datetime.datetime.fromtimestamp(t,datetime.timezone(datetime.timedelta(hours=h))).isoformat(timespec='seconds')
def now():return time.time()
origin=read(D/'origin.json')
end=origin['deadline']
def info(*x):print(iso(now()),*x,flush=True)
def progress(group,phase,devices=(),**kw):
    d=dict(at=now(),group=group,phase=phase,devices=list(devices),pid=os.getpid(),**kw)
    atomic(D/'state.json',d);append(D/'logs/progress.jsonl',d)
    info(group,phase,kw)
def decision(reason,**kw):
    append(D/'logs/decisions.jsonl',dict(at=now(),reason=reason,**kw))
def pathrow(g,i):return D/'train'/g/'rows'/('%05d.json'%i)
def stepfile(g,i):return D/'train'/g/'steps'/('%05d.json'%i)
def cache(i):return D/'train/B1/cache'/('%05d.json'%i)
def persist(p,v):
    if p.exists():
        q=p.parent/'archive'/(p.name+'.'+str(time.time_ns()))
        q.parent.mkdir(exist_ok=True);os.replace(p,q)
    atomic(p,v)
def eligible(g,r):
    return not r['stats']['env_failure'] and (g!='B1' or (r['success'] and r['stats']['python_calls']>r['stats']['python_errors']))
def exclusion(g,r):
    if r['stats']['env_failure']:return 'environment_'+r['stats'].get('error_type','failure')
    if g=='B1':
        if r['stats']['python_calls']<=r['stats']['python_errors']:return 'no_successful_python'
        if not r['success']:return 'grade_'+r['grade_method']
    return 'accepted'
def checkrow(g,r,i):
    assert r['index']==i and r['task_id']==ids[i] and r['plan']==H and r['group']==g
    s=r['stats'];assert s['seed']==42+i and s['sample']==(g!='B1')
    assert len(r['roles'])==len(r['input_ids'])<=s['prompt_tokens']+4096
    assert s['turns']<=10 and s['python_calls']<=9 and r['eligible']==eligible(g,r)
    roles=[0]*len(r['roles']);cur=s['prompt_tokens']
    for j,a in enumerate(r['trace'],1):
        assert cur==a['start']<a['end']<=len(roles) and a['turn']==j
        roles[cur:a['end']]=[j]*(a['end']-cur)
        if a['eos'] is not None:assert r['input_ids'][a['end']-1]==a['eos'] in (248044,248046)
        cur=a.get('context_end',a['end'])
    assert cur==len(roles) and r['roles']==roles and s['first_turn_tokens']==roles.count(1) and s['generated_tokens']==len(roles)-roles.count(0)
    if g!='B1' and not s['env_failure']:assert r['grade_method']=='not_scored' and r['success'] is None
def initial(g):
    if P['route']=='resume':
        a=parents[g]
        return dict(group=g,step=a['step'],cursor=64,consumed=a['consumed'],parent=True,path=a['path'],sha256=a['sha256'],plan=H1,pending=[])
    return dict(group=g,step=0,cursor=0,consumed=0,parent=False,plan=H,pending=[])
def latest(g):return read(D/'control'/('latest_'+g+'.json'),initial(g))
def common():return read(D/'control/common.json',dict(n=P['start'],groups={g:initial(g) for g in A}))
def verify():
    assert sha(R1/'plan.json')==sha('configs/formal.json')==H1 and P['parent_plan']==H1 and P['run']==D.name
    assert H== (D/'plan.sha256').read_text().strip()
    assert P['deadline']==origin['deadline']<=min(origin['start']+126000,origin['r1_start']+172800)
    for k,v in {**p1['hashes'],**P['files']}.items():assert sha(k)==v,k
    assert len(ids)==len(set(ids)) and (P['route']=='fresh' or ids[:64]==p1['ids'])
    for g in A:
        a=read(D/'control'/('import_'+g+'.json'));assert a['plan']==H and a['group']==g and a['entry']==initial(g)
def env():
    e={k:v for k,v in os.environ.items() if not any(x in k.upper() for x in ('PASSWORD','CREDENTIAL','TOKEN','API_KEY','SSH_AUTH','SECRET','PYTHONOPTIMIZE'))}
    e.update(PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',HF_HOME=str(D/'cache/hf'),HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',HF_HUB_DISABLE_PROGRESS_BARS='1',
      OMP_NUM_THREADS='3',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2',TRITON_CACHE_DIR=str(D/'cache/triton'),TOKENIZERS_PARALLELISM='false',
      OPD_RUN='p3_'+D.name,OPD_STOP=str(end-300))
    return e
p1=read(R1/'plan.json')
if (D/'plan.json').is_file():
    P=read(D/'plan.json');H=sha(D/'plan.json')
    ids=read(D/'manifests/candidates.json');parents=P['parents']
