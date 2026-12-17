"""CPU, no model generation. Verify original files and final R2 FP32/Adam and exported BF16 independently."""
from r2base import *
def verify_orig():
    assert sha('runtime_budget.json')==P['prior_budget_sha']
    originals=read('manifests/model_files.json')['files']
    out={}
    for p,expected in originals.items():
        f=Path(p)
        fast=Path('cache/fast_models')/f.parent.name/f.name
        for path in [f]+([fast] if fast.exists() else []):
            assert sha(path)==expected,path
            out[str(path)]=expected
    for g,a in parents.items():
        f=Path(a['path'])
        assert f.stat().st_mtime_ns==a['mtime_ns'] and sha(f)==a['sha256']
        out[str(f)]=a['sha256']
        for k,h in a['export'].items():
            file=f.parent/'model'/k;assert sha(file)==h;out[str(file)]=h
    atomic(D/'control/verified_originals.json',dict(plan=H,at=now(),files=out))
    print('originals verified',len(out))
def verify_ck(g):
    from runtime311 import compat
    compat()
    from r2state import checked_blob,check_payload
    from parent import torch,tg
    from safetensors import safe_open
    assert not torch.cuda.is_initialized()
    lock=read(D/'final_lock.json')
    assert lock['plan']==H and common()==lock
    ref=lock['groups'][g];export=read(D/'exports'/(g+'.json'))
    after=lock['hashes'][g]
    assert ref['cursor']==lock['n'] and ref['plan']==H and not ref['pending']
    assert export['bf16']==after and export['tensors']==320
    src=Path(export['path'])
    assert src==(D/'exports'/g)
    for k,h in export['files'].items():assert sha(src/k)==h
    files={};seen={}
    for f in src.glob('*.safetensors'):
        # Avoid costly mmap page faults on the network mount.
        from safetensors.torch import load
        for k,t in load(f.read_bytes()).items():
            name=k.replace('model.language_model.','model.',1)
            assert name not in seen;seen[name]=t
    with checked_blob(ref) as f:
        locations=collections.Counter()
        def mapper(storage,device):
            locations[device]+=storage.nbytes()
            return storage
        z=torch.load(f,map_location=mapper,mmap=True,weights_only=False)
        check_payload(z,ref);names=z['names']
        assert set(names)==set(seen) and len(names)==len(z['master'])==320
        assert sum(m.numel() for m in z['master'])==1881825088 and all(locations['cuda:'+str(i)] for i in range(3,8))
        opt=z['optimizer'];pg,=opt['param_groups']
        assert pg['lr']==2e-6 and pg['eps']==1e-8 and tuple(pg['betas'])==(.9,.999) and pg['weight_decay']==0. and pg['fused']
        assert z['scheduler']['last_epoch']==ref['step'] and z['scheduler']['_last_lr']==[2e-6]
        assert pg['params']==list(range(320)) and len(opt['state'])==320 and len(z['rng'][3])==8
        fp=hashlib.sha256();mom=hashlib.sha256();bf=hashlib.sha256()
        for i,(name,m) in enumerate(zip(names,z['master'])):
            st=opt['state'][i];assert int(st['step'])==ref['step']
            for key,w in (('master',m),('exp_avg',st['exp_avg']),('exp_avg_sq',st['exp_avg_sq'])):
                assert w.dtype==torch.float32 and w.shape==m.shape
                for piece in w.reshape(-1).split(4194304):
                    assert torch.isfinite(piece).all() and (key!='exp_avg_sq' or piece.min()>=0)
                tg(name+key,w,fp if key=='master' else mom)
            assert seen[name].dtype==torch.bfloat16 and torch.equal(seen[name],m.bfloat16())
            tg(name,seen[name],bf)
        assert bf.hexdigest()==after and after!=parents[g]['bf16'] and fp.hexdigest()!=parents[g]['master']
        assert not torch.cuda.is_initialized()
        record=dict(group=g,at=now(),plan=H,checkpoint=ref,export=export,bf16=after,master=fp.hexdigest(),moments=mom.hexdigest(),
           parameters=1881825088,tensors=len(names),storage_bytes=locations,all_finite=True,adam_steps=ref['step'],scheduler=z['scheduler'],
           previous=parents[g]['bf16'],bf16_matches_every_export_tensor=True)
    atomic(D/'control'/('verified_'+g+'.json'),record)
    print(g,'checked',after,ref['step'])
if __name__=='__main__':
    verify()
    if sys.argv[1]=='originals':verify_orig()
    else:
        assert sys.argv[1] in A
        verify_ck(sys.argv[1])
