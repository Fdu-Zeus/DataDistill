"""Synchronous HF generation, TRL loss, sharded FP32 AdamW master parameters. No model-server replica."""
import os,random,math,hashlib,time,resource,sys,json
import numpy as np
import torch
from transformers import AutoTokenizer,Qwen3_5ForCausalLM
from corpus import R,info,save,digest,read
from kernels_check import indices,distill
from pathlib import Path
os.environ['HF_DEACTIVATE_ASYNC_LOAD']='1'

def seed_all(seed=42):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
def state_rng():
    return [random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state_all()]
def rng_restore(r):
    random.setstate(r[0]);np.random.set_state(r[1]);torch.set_rng_state(r[2]);torch.cuda.set_rng_state_all(r[3])
def model_path(k):
    d=R/'cache/fast_models'/('Qwen3.5-'+k)
    return d if d.is_dir() else R/'cache'/('Qwen3.5-'+k)
def weights_hash(model):
    h=hashlib.sha256()
    with torch.no_grad():
        for k,p in model.named_parameters():
            h.update(k.encode())
            for c in p.detach().view(-1).split(16*1024*1024):
                h.update(memoryview(c.view(torch.uint8).cpu().numpy()))
    return h.hexdigest()
def load_model(k,source=None):
    t=time.monotonic();teacher=k=='9B';path=source or model_path(k)
    if not teacher:dm={'':0}
    else:
        n=read(path/'config.json')['text_config']['num_hidden_layers']
        dm={'model.embed_tokens':1,'model.rotary_emb':1,'model.norm':2,'lm_head':2,
            **{f'model.layers.{i}':1 if i<n//2 else 2 for i in range(n)}}
    model,detail=Qwen3_5ForCausalLM.from_pretrained(path,local_files_only=True,trust_remote_code=False,
        attn_implementation='sdpa',device_map=None,dtype=torch.bfloat16,output_loading_info=True)
    assert all(p.device.type=='cpu' for p in model.parameters())
    if teacher:
        from accelerate import dispatch_model
        for dev in (1,2):
            with torch.cuda.device(dev):
                for name,target in dm.items():
                    if target==dev:model.get_submodule(name).to(dev)
                torch.cuda.synchronize(dev)
        model=dispatch_model(model,device_map=dm,main_device=1)
    else:
        model.to(0)
        torch.cuda.synchronize(0)
    info('placement',[(d,round(torch.cuda.memory_allocated(d)/2**20),round(torch.cuda.memory_reserved(d)/2**20)) for d in sorted(set(dm.values()))])
    assert not any(detail.get(k) for k in ['missing_keys','mismatched_keys','unexpected_keys','error_msgs']),str(detail)[:400]
    model.requires_grad_(not teacher);model.eval()
    assert sum(p.numel() for p in model.parameters())==(8953803264 if teacher else 1881825088)
    if not teacher:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        assert model.lm_head.weight.data_ptr()==model.model.embed_tokens.weight.data_ptr()
    info('loaded',k,'in',round(time.monotonic()-t,2))
    return model
def tokenizer():
    tok=AutoTokenizer.from_pretrained(model_path('2B'),local_files_only=True,trust_remote_code=False)
    assert tok.pad_token_id==248044 and tok.eos_token_id==248046 and len(tok)==248077
    return tok
def peaks():
    return dict(peak_mib=[round(torch.cuda.max_memory_allocated(i)/2**20,1) for i in range(8)],
         reserved_mib=[round(torch.cuda.max_memory_reserved(i)/2**20,1) for i in range(8)],
         host_max_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
def ce(h,head,targets,ix):
    # Standard PyTorch cross entropy over assistant labels in 96-position chunks (offline B1 only).
    from torch.utils.checkpoint import checkpoint
    def block(h,w,t):
        return torch.nn.functional.cross_entropy((h@w.t()).float(),t,reduction='sum')
    return sum(checkpoint(block,h[0,x],head,targets[0,x+1],use_reentrant=False)
               for x in ix.split(96))/ix.numel()
def layer(n):
    return n.split('.')[2] if n.startswith('model.layers.') else n
class Engine:
    def __init__(self,student,teacher,group,lr=2e-6):
        assert group in ('B1','A1','A2')
        self.group,self.s,self.t,self.step=group,student,teacher,0
        self.names=[];self.params=[];self.master=[];sizes={i:0 for i in range(3,8)}
        for name,w in student.named_parameters():
            assert w.requires_grad and w.device.index==0
            dev=min(sizes,key=sizes.get);sizes[dev]+=w.numel()
            m=torch.nn.Parameter(w.detach().to(device=f'cuda:{dev}',dtype=torch.float32))
            self.names.append(name);self.params.append(w);self.master.append(m)
        assert sum(sizes.values())==1881825088
        self.opt=torch.optim.AdamW(self.master,lr=lr,betas=(0.9,0.999),eps=1e-8,weight_decay=0.,fused=True)
        self.sched=torch.optim.lr_scheduler.LambdaLR(self.opt,lambda _:1.0)
        assert set(map(id,self.master))=={id(v) for g in self.opt.param_groups for v in g['params']}
        if teacher is not None:
            ids={id(p) for p in teacher.parameters()}
            assert not ids.intersection(map(id,self.master+self.params))
            assert not any(p.requires_grad for p in teacher.parameters())
        self.teacher_head=None if group=='B1' else teacher.lm_head.weight.detach().to(0)
        info('master_shards',sizes,'unique',len(self.names))
    def backward(self,rec,scale):
        # Input token i is predicted by state i-1. Never replace sampled IDs by re-tokenized text.
        x=torch.tensor([rec['input_ids']],device=0,dtype=torch.long)
        roles=rec['roles'];assert len(roles)==x.shape[1] and not rec['stats']['env_failure']
        ix=indices(roles,self.group,x.device)
        n=ix.numel();self.s.train()
        if self.group!='B1':
            self.t.eval()
            with torch.no_grad():
                th=self.t.model(input_ids=x.to(1),use_cache=False,return_dict=True).last_hidden_state.to(0)
            assert not th.requires_grad and th.shape[1]==x.shape[1]
        h=self.s.model(input_ids=x,use_cache=False,return_dict=True).last_hidden_state
        if self.group=='B1':loss=ce(h,self.s.lm_head.weight,x,ix)
        else:
            loss,_,valid=distill(h,th,self.s.lm_head.weight,self.teacher_head,ix,n)
            assert int(valid)==n
        assert torch.isfinite(loss).item()
        (loss*scale).backward()
        return float(loss.detach()),n
    def update(self,batch,verify=False):
        start=time.monotonic()
        assert batch and (self.group=='B1' or all(r['policy_step']==self.step for r in batch))
        counts=[sum(v==1 if self.group=='A1' else v>0 for v in rec['roles']) for rec in batch]
        total=sum(counts)
        assert min(counts)>0
        self.opt.zero_grad(set_to_none=True);self.s.zero_grad(set_to_none=True)
        losses=[]
        for rec,n in zip(batch,counts):
            l,a=self.backward(rec,n/total);assert a==n;losses.append(l)
        grads={};changed={};master_delta={}
        with torch.no_grad():
            for name,p,m in zip(self.names,self.params,self.master):
                assert p.grad is not None,name
                m.grad=p.grad.detach().to(m.device,dtype=torch.float32)
                grads[name]=torch.linalg.vector_norm(m.grad)
                p.grad=None
            norm=math.sqrt(sum(float(x)**2 for x in grads.values()))
            if not math.isfinite(norm) or norm<=0:raise ValueError('invalid gradient norm')
            factor=min(1.,1./(norm+1e-6))
            for m in self.master:m.grad.mul_(factor)
            if self.t is not None:assert all(p.grad is None and not p.requires_grad for p in self.t.parameters())
            self.opt.step();self.sched.step()
            self.opt.zero_grad(set_to_none=True)
            for name,p,m in zip(self.names,self.params,self.master):
                w=m.to(0,dtype=p.dtype)
                if verify:
                    changed[name]=int((w!=p).sum())
                    master_delta[name]=float((m.detach()-p.detach().to(m.device,dtype=m.dtype)).abs().max())
                    assert torch.isfinite(w).all()
                p.copy_(w)
            self.step+=1
            assert all(int(st['step'])==self.step for st in self.opt.state.values()) and len(self.opt.state)==len(self.params)
            self.s.eval()
        out=dict(group=self.group,optimizer_step=self.step,policy_step=self.step-1,loss=sum(v*c for v,c in zip(losses,counts))/total,
            loss_tokens=total,grad_norm=norm,learning_rate=self.opt.param_groups[0]['lr'],gradient_tensors=len(grads),
            batch=len(batch),ids=[r['task_id'] for r in batch],sequence_tokens=sum(len(r['roles']) for r in batch),
            student_generated_tokens=sum(sum(x>0 for x in r['roles']) for r in batch) if self.group!='B1' else 0,
            teacher_context_tokens=sum(len(r['roles']) for r in batch) if self.group!='B1' else 0,
            teacher_scoring_tokens=total if self.group!='B1' else 0,
            update_seconds=time.monotonic()-start,**peaks())
        if verify:
            layers=set(map(layer,self.names))
            assert layers=={layer(n) for n,x in grads.items() if float(x)>0}
            bf16_unchanged=sorted(layers-{layer(n) for n,x in changed.items() if x>0})
            info('audit', 'BF16 groups unchanged',bf16_unchanged,'FP32 groups unchanged',sorted(layers-{layer(n) for n,x in master_delta.items() if x>0}))
            assert not (set(bf16_unchanged)-{'model.norm.weight'}),bf16_unchanged
            assert layers=={layer(n) for n,x in master_delta.items() if x>0}
            out['verification']=dict(gradient_norms={n:float(v) for n,v in grads.items()},changed_bf16_elements=changed,fp32_max_delta=master_delta,
                                     layers=sorted(layers),optimizer_excludes_teacher=True)
        return out
    def checkpoint(self,folder,extra):
        t=time.monotonic();folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
        # Single atomic checkpoint. BF16 actor is reconstructed exactly by casting saved FP32 masters.
        file=folder/'state.pt';temp=folder/'writing.pt'
        data={'group':self.group,'step':self.step,'names':self.names,'master':[m.detach() for m in self.master],
            'optimizer':self.opt.state_dict(),'scheduler':self.sched.state_dict(),'rng':state_rng(),'extra':extra,
            'student':'15852e8c16360a2fea060d615a32b45270f8a8fc','teacher':'c202236235762e1c871ad0ccb60c8ee5ba337b9a'}
        with temp.open('wb') as f:
            torch.save(data,f);f.flush();os.fsync(f.fileno())
        os.replace(temp,file)
        return dict(path=str(file),bytes=file.stat().st_size,seconds=time.monotonic()-t,step=self.step)
    def restore(self,file):
        # Only read this job's own, private and freshly written checkpoint.
        data=torch.load(file,map_location='cpu',weights_only=False,mmap=True)
        assert data['names']==self.names and data['group']==self.group
        self.step=data['step']
        with torch.no_grad():
            for p,m,saved in zip(self.params,self.master,data['master']):
                m.copy_(saved);p.copy_(m.to(p.dtype))
        self.opt.load_state_dict(data['optimizer']);self.sched.load_state_dict(data['scheduler'])
        rng_restore(data['rng'])
        assert all(int(st['step'])==self.step for st in self.opt.state.values())
        return data['extra']
