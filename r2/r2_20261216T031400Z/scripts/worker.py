"""Independent synchronous processes. Demo tasks may run on two disjoint 9B replicas."""
from r2base import *
import fcntl
import budget
import safeenv
assert Path(safeenv.__file__).resolve()==D/'scripts/safeenv.py' and safeenv.ROOT==ROOT
verify()
from corpus import Corpus
from engine import torch,Engine,tokenizer,seed_all,load_model,weights_hash,layer
from r2state import tensors,commit,restore,eval_weights
def checkteacher(t):
    assert all(not p.requires_grad and p.grad is None for p in t.parameters())
    h=weights_hash(t);assert h==p1['teacher_hash'];return h
def loadlog(g,mode,begin,**kw):
    append(D/'logs/loads.jsonl',dict(group=g,at=now(),mode=mode,seconds=now()-begin,**kw))
def make(c,t,tok,i,g,e=None):
    r=c.run('train',ids[i],t,tok,42+i,g!='B1',4096,10,score=g=='B1')
    r.update(group=g,index=i,run=D.name,plan=H,policy_step=None if g=='B1' else e.step,eligible=eligible(g,r),exclusion=exclusion(g,r))
    checkrow(g,r,i)
    return r
def demo(first,n):
    from pair import load_pair
    start=now();seed_all();c=Corpus();c.load('train');tok=tokenizer()
    t=load_pair(first);checkteacher(t);loadlog('B1','demo',start,first=first)
    start=now();count=0;spent=0
    lo=latest('B1')['cursor']; assert P['dual'] and first in (1,6)
    for i in range(lo,n):
        if cache(i).exists():continue
        if (D/'control'/('halt_demo_'+str(n))).exists() or now()>end-P['eval_reserve']-P['safety']-300:break
        with (D/'control'/('claim_%05d'%i)).open('a') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:continue
            if cache(i).exists():continue
            atomic(D/('control/demo%d.json'%first),dict(at=now(),start=start,i=i,count=count,n=n,spent=spent))
            r=make(c,t,tok,i,'B1');r.update(replica=first,finished=now(),began_stage=start)
            atomic(cache(i),r,True)
            budget.refresh('B1',i,r);count+=1;spent+=r['stats']['wall_seconds']
            info('demo',i,ids[i],r['exclusion'],count)
    h=checkteacher(t)
    atomic(D/('control/demo%d.json'%first),dict(at=now(),start=start,count=count,n=n,spent=spent,done=True))
    append(D/'logs/teachers.jsonl',dict(first=first,n=n,count=count,before=p1['teacher_hash'],after=h,start=start,end=now(),spent=spent))
def train(g,n):
    assert g in A and n in P['levels']
    ref=latest(g);first_step=initial(g)['step'];cursor=ref['cursor']
    assert common()['n']<=cursor<=n
    devices=[0,3,4,5,6,7] if g=='B1' and P['dual'] else list(range(8))
    start=now()
    progress(g,'load',devices,cursor=cursor,target=n)
    seed_all();c=Corpus();c.load('train');tok=tokenizer();s=load_model('2B')
    assert weights_hash(s)==p1['student_hash']
    t=None if g=='B1' and P['dual'] else load_model('9B')
    if t is not None:checkteacher(t)
    e=Engine(s,t,g,lr=2e-6);restore(e,ref)
    loadlog(g,'train',start,cursor=cursor,step=e.step)
    consumed=ref['consumed'];batch=[]
    for i in ref['pending']:
        r=read(pathrow(g,i));checkrow(g,r,i);assert r['eligible'] and i<cursor;batch.append(r)
    assert len(batch)<2
    last=ref;streak=0
    def update():
        nonlocal consumed,batch
        init=e.step==first_step
        signatures=tensors(e.master) if init else []
        result=e.update(batch,verify=init)
        result.update(plan=H,run=D.name,indices=[r['index'] for r in batch],stage=n,before_step=e.step-1,
                      tail=len(batch)==1,fp32_changed=None,at=now())
        if init:
            after=tensors(e.master)
            changed=sorted({layer(k) for k,x,y in zip(e.names,signatures,after) if x!=y})
            assert changed==sorted(set(map(layer,e.names))) and len(changed)==26
            result.update(fp32_changed=changed,fp32_before=signatures,fp32_after=after,
                teacher_frozen=checkteacher(t) if t is not None else 'verified_offline',
                objective='CE' if g=='B1' else 'KL(student||teacher)')
            info('first update checked',changed)
        assert math.isfinite(result['loss']) and result['grad_norm']>0
        assert result['loss_tokens']==sum(v['stats']['first_turn_tokens' if g=='A1' else 'generated_tokens'] for v in batch)
        persist(stepfile(g,e.step),result)
        consumed+=len(batch);batch=[]
        progress(g,'updated',devices,step=e.step,cursor=cursor,exposures=consumed,target=n,
                 loss=result['loss'],loss_tokens=result['loss_tokens'],grad_norm=result['grad_norm'])
        return result['update_seconds']
    while cursor<n:
        i=cursor
        progress(g,'replay' if g=='B1' else 'rollout',devices,step=e.step,cursor=i,target=n)
        if g=='B1':
            if not cache(i).is_file():
                assert t is not None and not P['dual']
                atomic(cache(i),make(c,t,tok,i,g),True)
            r=read(cache(i));checkrow(g,r,i);assert r['policy_step'] is None
        else:
            r=make(c,s,tok,i,g,e)
        persist(pathrow(g,i),r)
        streak=streak+1 if r['stats']['env_failure'] else 0
        assert streak<8,'8 consecutive infrastructure failures'
        if r['eligible']:batch.append(r)
        cursor+=1
        upd=update() if len(batch)==2 or (cursor==n and batch) else 0.
        budget.refresh(g,i,r,upd)
        diff=e.step-first_step
        if cursor==n or (upd and (diff==1 or diff%8==0)):
            assert not batch
            last=commit(e,cursor,consumed,[],n,'boundary' if cursor==n else 'periodic')
        if cursor<n and budget.should_stop(g,cursor,n):
            if last['cursor']<cursor and now()<end-P['eval_reserve']-P['safety']+180:
                commit(e,cursor,consumed,[v['index'] for v in batch],n,'time_stop')
            if t is not None:checkteacher(t)
            sys.exit(75)
    assert not batch and last['cursor']==n and last['consumed']==consumed
    h=checkteacher(t) if t is not None else p1['teacher_hash']
    b=weights_hash(s)
    row=dict(group=g,plan=H,cursor=n,step=e.step,consumed=consumed,teacher_after=h,bf16=b,
             checkpoint=last['sha256'],seconds=now()-start,at=now())
    append(D/'logs/group_done.jsonl',row)
    progress(g,'group_done',devices,**{k:v for k,v in row.items() if k not in ('at','group')})
def export(s,tok,g,h):
    from safetensors import safe_open
    folder=D/'exports'/g
    if g=='B0':
        from engine import model_path
        return dict(path=str(model_path('2B')),bf16=h,original=True,revision=P['student_rev'])
    if not folder.exists():
        tmp=folder.with_name(g+'.tmp.'+uuid.uuid4().hex)
        s.save_pretrained(tmp,safe_serialization=True);tok.save_pretrained(tmp)
        os.replace(tmp,folder)
    params=dict(s.named_parameters());seen=set()
    for f in folder.glob('*.safetensors'):
        with safe_open(f,framework='pt',device='cpu') as fm:
            for k in fm.keys():
                k1=k.replace('model.language_model.','model.',1)
                assert k1 not in seen
                assert torch.equal(params[k1].detach().cpu(),fm.get_tensor(k))
                seen.add(k1)
    assert seen==set(params)
    return dict(path=str(folder),bf16=h,tensors=len(seen),files={p.name:sha(p) for p in sorted(folder.iterdir()) if p.is_file()})
def evaluate(g,mode):
    lock=read(D/'final_lock.json')
    assert g in GROUPS and lock['plan']==H and lock['n']==common()['n']
    start=now();progress(g,'loading_'+mode,[0])
    seed_all();tok=tokenizer();s=load_model('2B')
    h=eval_weights(s,g,lock['groups'].get(g))
    assert lock['hashes'][g]==h
    if mode=='eval':
        descriptor=export(s,tok,g,h)
        atomic(D/'exports'/(g+'.json'),descriptor,True)
    c=Corpus();targets=p1['eval_ids']
    if mode=='diagnostic':
        size=read(D/'diag_lock.json')['n'];assert size in [16,32,64]
        targets={'diagnostic':read(D/'manifests/diagnostic.json')[:size]}
    loadlog(g,mode,start)
    for k in targets:
        split=k if k!='diagnostic' else 'train';c.load(split,final=True)
        want=targets[k]
        if split!='train':assert c.ids[k]==want
        path=D/'eval'/(g+'_'+k+'.jsonl')
        recs=lines(path)
        assert [r['task_id'] for r in recs]==want[:len(recs)] and all(r['weight_hash']==h and r['plan']==H for r in recs)
        for j in range(len(recs),len(want)):
            if now()>=end-(300 if mode=='eval' else P['safety']):sys.exit(75)
            progress(g,'evaluate_'+k,[0],cursor=j,target=len(want))
            r=c.run(split,want[j],s,tok,42,False,4096,10)
            r.update(group=g,run=D.name,plan=H,weight_hash=h,split=k,ordinal=j)
            append(path,r)
        assert len(lines(path))==len(want)
    assert h==weights_hash(s)
    atomic(D/'control'/(mode+'_'+g+'.json'),dict(group=g,bf16=h,plan=H,n=sum(map(len,targets.values()))),True)
    progress(g,'finished_'+mode,[0])
if __name__=='__main__':
    mode,g,n=sys.argv[1:]
    if mode=='demo':demo(int(g),int(n))
    elif mode=='train':train(g,int(n))
    else:assert mode in ['eval','diagnostic'];evaluate(g,mode)
