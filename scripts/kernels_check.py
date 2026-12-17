"""Use the official TRL objective. Select the portable upstream torch backend on nodes without a compiler."""
import sys,os,json,torch,hashlib,time
from pathlib import Path
R=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(R/'upstream/trl-89c004d654083c4df565d0bb6200c5a31dcf4d60'))
from trl.kernels import chunked_logprob as cl,chunked_divergence as cd
from trl.trainer.distillation_trainer import _chunked_divergence_loss
cl._TRITON_AVAILABLE=False
cd.TOKEN_CHUNK_SIZE=128
def distill(hs,ht,ws,wt,indices,denom):
    # Compact valid positions just as the upstream Triton path does. Do not alter history.
    a,b=hs.index_select(1,indices),ht.index_select(1,indices)
    mask=torch.ones((1,indices.numel()),dtype=torch.long,device=a.device)
    return _chunked_divergence_loss(a,b,ws,wt,mask,beta=1.,temperature=1.,num_items_in_batch=denom)
def indices(roles,group,device):
    assert roles[0]==0
    v=[i-1 for i,r in enumerate(roles) if r>0 and (group!='A1' or r==1)]
    assert v and min(v)>=0 and max(v)<len(roles)-1
    return torch.tensor(v,device=device,dtype=torch.long)
def check():
    torch.manual_seed(42);d='cuda:0'
    roles=[0,0,0,1,1,0,0,2,2,0]
    assert indices(roles,'A1',d).tolist()==[2,3] and indices(roles,'A2',d).tolist()==[2,3,6,7]
    result=[]
    for dtype in (torch.float32,torch.bfloat16):
        for group in ('A1','A2'):
            v=33000
            hs=torch.randn(1,10,32,device=d,dtype=dtype,requires_grad=True)
            ht=torch.randn(1,10,64,device=d,dtype=dtype)
            ws=(torch.randn(v,32,device=d,dtype=dtype)*0.1).requires_grad_()
            wt=torch.randn(v,64,device=d,dtype=dtype)*0.1
            ix=indices(roles,group,d)
            loss,ent,n=distill(hs,ht,ws,wt,ix,ix.numel())
            loss.backward()
            assert int(n)==ix.numel() and not wt.requires_grad and wt.grad is None
            assert hs.grad[0].abs().sum(-1).nonzero().view(-1).tolist()==ix.tolist()
            a=hs.detach().float().requires_grad_();w=ws.detach().float().requires_grad_()
            l=(a[:,ix]@w.T).log_softmax(-1);q=(ht.float()[:,ix]@wt.float().T).log_softmax(-1)
            ref=(l.exp()*(l-q)).sum(-1).mean()
            ref.backward()
            errors=[float((p.grad.float()-r.grad).norm()/r.grad.norm()) for p,r in [(hs,a),(ws,w)]]
            err=float((loss.detach()-ref.detach()).abs())
            print(dtype,group,'loss error',err,'relative gradient errors',errors,flush=True)
            assert err<1e-4 and max(errors)<(0.012 if dtype==torch.bfloat16 else 1e-4)
            result.append(dict(dtype=str(dtype),group=group,loss_error=err,gradient_relative_errors=errors,n=int(n)))
    Path('runs/p2/kernel_pass.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':check()
