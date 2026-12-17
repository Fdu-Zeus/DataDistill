"""Durable 3-slot checkpoint ring per group, plus immutable parent mapping.
The previous common point and most recent commit are never overwritten.
"""
from r2base import *
from engine import torch,weights_hash,state_rng,rng_restore
from contextlib import contextmanager
from parent import tg
def tensors(seq):
    return [hashlib.sha256(memoryview(t.detach().view(-1).view(torch.uint8).cpu().numpy())).hexdigest() for t in seq]
def complete_opt(e):
    a,=e.opt.param_groups
    assert e.sched.last_epoch==e.step and e.sched.get_last_lr()==[2e-6]
    assert a['lr']==2e-6 and tuple(a['betas'])==(0.9,0.999) and a['eps']==1e-8 and a['weight_decay']==0 and a['fused']
    assert {m.device.index for m in e.master}==set(range(3,8)) and len(e.master)==320
    assert sum(m.numel() for m in e.master)==1881825088
    if e.step:
        assert len(e.opt.state)==320
        for m in e.master:
            state=e.opt.state[m];assert int(state['step'])==e.step
            assert all(state[k].device==m.device and state[k].dtype==torch.float32 and state[k].shape==m.shape for k in ('exp_avg','exp_avg_sq'))
def move_hash(f,out):
    h=hashlib.sha256()
    while True:
        b=f.read(16*1024*1024)
        if not b:break
        h.update(b)
        if out is not None:assert out.write(b)==len(b)
    return h.hexdigest()
@contextmanager
def checked_blob(ref):
    p=Path(ref['path']).resolve()
    if ref.get('parent'):
        assert p==(ROOT/parents[ref['group']]['path']).resolve() and ref['plan']==H1
    else:
        assert p.is_relative_to(D/'checkpoints'/ref['group']) and ref['plan']==H
    f=os.memfd_create('r2_snapshot',os.MFD_CLOEXEC)
    with os.fdopen(f,'w+b') as buf,p.open('rb') as src:
        assert move_hash(src,buf)==ref['sha256']
        buf.flush()
        yield '/proc/self/fd/'+str(f)
def check_payload(data,ref):
    g=ref['group'];x=data['extra']
    assert data['step']==ref['step'] and data['group']==g==x['group']
    assert x['cursor']==ref['cursor'] and x['consumed']==ref['consumed']
    assert x['plan']==ref['plan'] and data['student']==P['student_rev'] and data['teacher']==P['teacher_rev']
    if ref.get('parent'):
        assert P['route']=='resume' and x['settings']==p1 and x['original_run']==OLD and ref==initial(g)
    else:
        assert x['run']==D.name and x['plan']==H and x['parent_plan']==H1 and x['pending']==ref['pending']
        assert x['cache_cursor']==x['cursor'] and x['last_row_sha']==sha(pathrow(g,x['cursor']-1))
        if x['step']>initial(g)['step']:assert x['last_step_sha']==sha(stepfile(g,x['step']))
def restore(e,ref):
    g=e.group;assert ref['group']==g
    start=now()
    if 'path' not in ref:
        assert P['route']=='fresh' and not e.step and weights_hash(e.s)==p1['student_hash']
        complete_opt(e);return
    with checked_blob(ref) as mem:
        data=torch.load(mem,map_location='cpu',weights_only=False,mmap=True)
        check_payload(data,ref);assert data['names']==e.names
        x=e.restore(mem);assert x==data['extra']
        complete_opt(e)
        assert all(torch.equal(a,b) for a,b in zip(state_rng()[3],data['rng'][3]))
        if ref.get('parent'):
            assert weights_hash(e.s)==parents[g]['bf16']
            f=hashlib.sha256();m=hashlib.sha256()
            for name,w in zip(e.names,e.master):
                tg(name+'master',w.detach().cpu(),f)
                for k in ('exp_avg','exp_avg_sq'):tg(name+k,e.opt.state[w][k].cpu(),m)
            assert f.hexdigest()==parents[g]['master'] and m.hexdigest()==parents[g]['moments']
        del data
    append(D/'logs/restores.jsonl',dict(at=now(),group=g,seconds=now()-start,entry=ref,linked_plan=H,verified=True))
    info('restored',g,e.step,ref['cursor'])
def commit(e,cursor,consumed,pending,stage,phase):
    g=e.group;start=now()
    complete_opt(e)
    avoid={latest(g).get('slot'),common()['groups'][g].get('slot')}
    slot=next(i for i in range(3) if i not in avoid)
    folder=D/'checkpoints'/g/str(slot);folder.mkdir(parents=True,exist_ok=True)
    dst=folder/'state.pt'
    assert shutil.disk_usage(D).free>35*1024**3
    progress(g,'checkpoint',range(3,8),cursor=cursor,step=e.step,target=stage)
    x=dict(group=g,plan=H,run=D.name,parent_plan=H1,step=e.step,cursor=cursor,consumed=consumed,
        cache_cursor=cursor,pending=pending,stage=stage,phase=phase,last_row_sha=sha(pathrow(g,cursor-1)),
        last_step_sha=sha(stepfile(g,e.step)) if e.step>initial(g)['step'] else None)
    data=dict(group=g,step=e.step,names=e.names,master=[m.detach() for m in e.master],
              optimizer=e.opt.state_dict(),scheduler=e.sched.state_dict(),rng=state_rng(),extra=x,
              student=P['student_rev'],teacher=P['teacher_rev'])
    tmp=folder/'writing.pt'
    with os.fdopen(os.memfd_create('r2_save',os.MFD_CLOEXEC),'w+b') as f:
        torch.save(data,f);f.flush();size=f.tell();f.seek(0)
        with tmp.open('wb') as out:
            h=move_hash(f,out);out.flush();os.fsync(out.fileno())
        assert tmp.stat().st_size==size and (size>22_000_000_000 or e.step==0)
    os.replace(tmp,dst)
    entry=dict(group=g,plan=H,step=e.step,cursor=cursor,consumed=consumed,pending=pending,
               slot=slot,path=str(dst),parent=False,sha256=h,bytes=size,seconds=now()-start,at=now(),phase=phase)
    atomic(D/'control'/('latest_'+g+'.json'),entry)
    append(D/'logs/checkpoints.jsonl',entry)
    info('saved',g,entry)
    return entry
def eval_weights(s,g,ref):
    assert weights_hash(s)==p1['student_hash']
    if g!='B0':
        with checked_blob(ref) as buf:
            z=torch.load(buf,weights_only=False,mmap=True,map_location='cpu');check_payload(z,ref)
            assert z['names']==[k for k,_ in s.named_parameters()]
            with torch.no_grad():
                for p,m in zip(s.parameters(),z['master']):p.copy_(m.bfloat16())
            del z
    return weights_hash(s)
