"""Validate R1 state with its original plan. Read-only CPU audit, no weight updates."""
from pathlib import Path
import os,time,hashlib,json,sys,random,collections
import numpy as np,torch
from safetensors import safe_open
D=Path(__file__).resolve().parents[1]
old='p3_1797356122';R=Path('runs/p3')/old
H='ec61cc3b6e9a2251b6e4e65e023a72aef267b3a78f554798b705c7b8c36010ef'
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def events(p):return [json.loads(l) for l in Path(p).open('rb') if l.strip()]
def save(p,d):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=2,allow_nan=False));os.replace(tmp,p)
def tg(k,p,h):
    h.update(k.encode())
    for t in p.detach().view(-1).split(8*1024*1024):h.update(memoryview(t.contiguous().view(torch.uint8).numpy()))
def check(g):
    begin=time.monotonic(); p=read(R/'plan.json')
    assert sha(R/'plan.json')==sha('configs/formal.json')==H
    assert all(sha(f)==v for f,v in p['hashes'].items())
    t=read(R/'training.json')[g];assert t==read(R/f'{g}_done.json')
    path=Path('checkpoints')/('formal_'+old)/g/'state.pt'
    ck=[a for a in events(R/'checkpoints.jsonl') if a['group']==g][-1]
    assert path.resolve()==Path(ck['path']) and path.stat().st_size==ck['bytes'] and ck['cursor']==64
    log=R/(g+('_demos.jsonl' if g=='B1' else '_rollouts.jsonl'))
    u=R/f'{g}_steps.jsonl';assert sha(u)==t['steps_sha'] and sha(log)==t['episodes_sha']
    rows=events(log);steps=events(u)
    eligible=[v['task_id'] for v in rows if not v['stats']['env_failure'] and (g!='B1' or v['success'] and v['stats']['python_calls']>v['stats']['python_errors'])]
    assert [v['task_id'] for v in rows]==p['ids'] and all(v['plan']==H for v in rows+steps)
    assert len(eligible)==t['exposures'] and sum((v['ids'] for v in steps),[])==eligible
    assert len(steps)==t['steps']==ck['step'] and sum(v['loss_tokens'] for v in steps)==t['loss_tokens']
    assert all(v['optimizer_step']==j+1 and v['batch']==len(v['ids']) for j,v in enumerate(steps))
    assert t['teacher_before']==p['teacher_hash']==t['teacher_after'] and t['student_before']==p['student_hash']
    print(g,'verified logs',len(rows),len(steps),'hash',time.time(),flush=True)
    st=path.stat(); digest=sha(path);print(g,'sha',digest,time.time(),flush=True)
    places=collections.Counter()
    def mapper(storage,loc):
        places[loc]+=storage.nbytes();return storage
    data=torch.load(path,map_location=mapper,weights_only=False,mmap=True)
    x=data['extra']; assert data['group']==x['group']==g and x['original_run']==old and x['settings']==p and x['plan']==H
    assert x['cursor']==64 and x['consumed']==len(eligible) and data['step']==len(steps)
    assert data['student']=='15852e8c16360a2fea060d615a32b45270f8a8fc' and data['teacher']=='c202236235762e1c871ad0ccb60c8ee5ba337b9a'
    assert len(data['names'])==len(set(data['names']))==len(data['master'])==320
    assert sum(m.numel() for m in data['master'])==1881825088
    rng=data['rng'];random.Random().setstate(rng[0]);np.random.RandomState().set_state(rng[1]);torch.Generator().set_state(rng[2])
    assert len(rng[3])==8 and all(v.dtype==torch.uint8 and v.numel()>0 for v in rng[3])
    sch=data['scheduler'];assert sch['last_epoch']==data['step'] and sch['_last_lr']==[2e-6]
    o=data['optimizer'];a,=o['param_groups']
    assert a['lr']==2e-6 and tuple(a['betas'])==(0.9,0.999) and a['eps']==1e-8 and a['weight_decay']==0 and a['fused']
    assert a['params']==list(range(320)) and len(o['state'])==320
    assert all(places[f'cuda:{k}']>0 for k in range(3,8)),places
    bf=hashlib.sha256(); fp=hashlib.sha256();mo=hashlib.sha256()
    for i,(k,m) in enumerate(zip(data['names'],data['master'])):
        z=o['state'][i]
        assert int(z['step'])==data['step']
        for field,w in (('master',m),('exp_avg',z['exp_avg']),('exp_avg_sq',z['exp_avg_sq'])):
            assert w.shape==m.shape and w.dtype==torch.float32
            for piece in w.flatten().split(4*1024*1024):
                assert torch.isfinite(piece).all() and (field!='exp_avg_sq' or piece.min()>=0)
            tg(k+field,w,fp if field=='master' else mo)
        tg(k,m.bfloat16(),bf)
    assert bf.hexdigest()==t['student_after']
    exports={};loaded={}
    for f in (path.parent/'model').glob('*.safetensors'):
        exports[f.name]=sha(f)
        with safe_open(f,framework='pt',device='cpu') as fm:
            for k in fm.keys():loaded[k]=fm.get_tensor(k)
    print('export keys',list(loaded)[:3],len(loaded),flush=True)
    for k,m in zip(data['names'],data['master']):
        k1=k if k in loaded else k.replace('model.','model.language_model.',1)
        assert loaded[k1].dtype==torch.bfloat16 and torch.equal(loaded[k1],m.bfloat16()),k
    assert path.stat().st_mtime_ns==st.st_mtime_ns
    report=dict(group=g,old=old,path=str(path),sha256=digest,mtime_ns=st.st_mtime_ns,bytes=st.st_size,parent_plan=H,
        training=t,step=data['step'],consumed=x['consumed'],cursor=64,tail_batch=steps[-1]['batch'],pending=0,settings_verified=True,
        bf16=bf.hexdigest(),master=fp.hexdigest(),moments=mo.hexdigest(),export=exports,optimizer_devices=places,
        rng_cuda=[v.numel() for v in rng[3]],scheduler=sch,lr=a['lr'],names_count=len(data['names']),
        seconds=time.monotonic()-begin,torch=torch.__version__)
    save(D/'control'/('parent_'+g+'.json'),report)
    print('validated',g,report['seconds'],time.time(),flush=True)
if __name__=='__main__':check(sys.argv[1])
