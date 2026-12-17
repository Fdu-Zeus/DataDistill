import hashlib,json,os,random,time,tempfile,subprocess,resource
from pathlib import Path
import pyarrow.parquet as pq
R=Path(__file__).resolve().parents[1]
def digest(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text())
def save(p,v):
    p=Path(p);p.parent.mkdir(exist_ok=True,parents=True)
    q=p.with_suffix('.partial')
    with q.open('w') as f:json.dump(v,f,allow_nan=False,ensure_ascii=False,indent=2);f.flush();os.fsync(f.fileno())
    os.replace(q,p)
def append(p,v):
    with Path(p).open('a') as f:f.write(json.dumps(v,ensure_ascii=False,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
def events(p):
    if not Path(p).exists():return []
    with Path(p).open('rb') as f:return [json.loads(l) for l in f if l.strip()]
def info(*x):print(time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),*x,flush=True)
def grade(task,answer):
    if not answer or not str(answer).strip() or len(str(answer))>1000:return dict(success=False,grade_method='invalid')
    inp=dict(gold=str(task['answer']),candidate=str(answer),atol=float(task['atol'] or 0),rtol=float(task['rtol'] or 0),reward_mode=task['reward_mode'])
    with tempfile.TemporaryDirectory(prefix='opd_score_',dir='/tmp') as d:
        os.chmod(d,0o555)
        r=subprocess.run([str(R/'.grader/bin/python'),'-IB',str(R/'scripts/grade_one.py')],input=json.dumps(inp),text=True,
            capture_output=True,env={'PATH':'/usr/bin:/bin','LC_ALL':'C.UTF-8'},cwd=d,timeout=20,close_fds=True)
        if r.returncode:raise RuntimeError('grader process failure '+str(r.returncode))
        return json.loads(r.stdout)
class Corpus:
    def __init__(self,root=R):
        self.m=read(root/'manifests/data_manifest.json')['tasks']
        self.ids={k:read(root/('manifests/'+k+'_ids.json')) for k in ['train','dev','test']}
        assert len(set(sum(self.ids.values(),[])))==sum(map(len,self.ids.values()))
        self.cache={};self.root=root
        self.verified=set()
    def load(self,k,final=False):
        assert k in self.ids and (k=='train' or final)
        sp={'train':'train','dev':'eval_verified','test':'test_verified'}[k]
        p=R/f'upstream/{sp}-00000-of-00001.parquet'
        item,=[x for x in read(R/'manifests/data.json')['siblings'] if x['rfilename']=='data/'+p.name]
        assert digest(p)==item['lfs']['sha256']
        wanted=set(self.ids[k])
        cols=['task_id','question','files','answer','reward_mode','rtol','atol']
        self.cache[k]={x['task_id']:x for x in pq.read_table(p,columns=cols).to_pylist() if x['task_id'] in wanted}
        assert wanted==set(self.cache[k])
    def get(self,k,task_id):
        row=self.cache[k][task_id];m=self.m[task_id]
        assert m['split']==k and set(m['files'])==set(row['files'])
        fs={}
        for name,h in m['files'].items():
            path=self.root/'files'/h
            assert len(h)==64 and all(c in '0123456789abcdef' for c in h)
            if h not in self.verified:
                assert path.is_file() and not path.is_symlink() and digest(path)==h
                self.verified.add(h)
            fs[name]=str(path.absolute())
        return dict(task_id=task_id,question=row['question'],files=list(dict.fromkeys(row['files']))),fs
    def run(self,k,i,model,tok,seed,sample,cap,turns,score=True):
        from episodes import episode
        row,fs=self.get(k,i)
        t=time.perf_counter();rec=episode(model,tok,row,fs,seed=seed,sample=sample,max_tokens=cap,max_turns=turns)
        s=rec['stats'];m=self.m[i]
        rec.update(task_id=i,source=m['source'],cluster=m.get('cluster',m['source']),success=None,grade_method='not_scored')
        if score and not s['env_failure']:
            try:rec.update(grade(self.cache[k][i],rec['answer']))
            except subprocess.TimeoutExpired:
                s.update(env_failure=True,timeout=True,error_type='grader_timeout')
            except (RuntimeError,OSError,json.JSONDecodeError,UnicodeError) as err:
                s.update(env_failure=True,error_type='grader_'+type(err).__name__)
                info('grader_failure',i,s['error_type'])
        if s['env_failure']:rec.update(success=False,grade_method='environment_failure')
        s['wall_seconds']=time.perf_counter()-t
        info(k,i,'gen',s['generated_tokens'],'tools',s['python_calls'],'turns',s['turns'],'stop',s['stop_reason'],'wall',round(s['wall_seconds'],2))
        return rec
    def order(self,seed=42):
        rng=random.Random(seed)
        from collections import defaultdict
        groups=defaultdict(list)
        for x in sorted(self.ids['train']):
            m=self.m[x]; groups[m.get('cluster',m['source'])].append(x)
        for v in groups.values():rng.shuffle(v)
        ids=[]
        while groups:
            keys=sorted(groups);rng.shuffle(keys)
            for k in keys:
                ids.append(groups[k].pop())
                if not groups[k]:del groups[k]
        return ids
