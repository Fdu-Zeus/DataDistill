"""P0 only. Verify pinned trainer imports and loss semantics with a tiny CPU tensor. No optimizer."""
import os,sys,json,hashlib
from pathlib import Path
root=Path(__file__).resolve().parent.parent
commit='89c004d654083c4df565d0bb6200c5a31dcf4d60'
pkg=root/'upstream'/('trl-'+commit)
sys.path.insert(0,str(pkg))
import torch,accelerate,transformers
from trl import DistillationTrainer,DistillationConfig
from trl.trainer.distillation_trainer import _chunked_divergence_loss
import inspect
assert Path(inspect.getfile(DistillationTrainer)).resolve().is_relative_to(pkg)
fields=DistillationConfig.__dataclass_fields__
defaults={k:fields[k].default for k in ('beta','temperature','top_p','top_k','max_tool_calling_iterations')}
assert defaults['beta']==1 and defaults['temperature']==1
torch.manual_seed(42)
s,t=torch.randn(1,8,7),torch.randn(1,8,9)
ws,wt=torch.randn(113,7),torch.randn(113,9)
# Two prompt positions, A1 (two), observation (two), A2/EOS (two), pad (one).
# The first completion is predicted by the last prompt hidden state.
def test(turn):
    mask=torch.tensor([[1,1,0,0,int(turn==2),int(turn==2),0]],dtype=torch.long)
    a,b=s[:,1:].clone(),t[:,1:].clone()
    loss,_,count=_chunked_divergence_loss(a,b,ws,wt,mask,beta=defaults['beta'],num_items_in_batch=mask.sum())
    lp=(a@ws.T).double().log_softmax(-1);lq=(b@wt.T).double().log_softmax(-1)
    ref=((lp.exp()*(lp-lq)).sum(-1)*mask).sum()/mask.sum()
    torch.testing.assert_close(loss.double(),ref,atol=2e-5,rtol=2e-5)
    b[~mask.bool()]+=20
    again,_,_=_chunked_divergence_loss(a,b,ws,wt,mask,beta=1.,num_items_in_batch=mask.sum())
    torch.testing.assert_close(loss,again,rtol=0,atol=1e-6)
    assert int(count)==2*turn
    return dict(valid=int(count),loss=loss.item(),ref=ref.item(),error=abs(loss.item()-ref.item()),masked_invariant=True)
out=dict(sha=commit,version=(pkg/'VERSION').read_text().strip(),torch=torch.__version__,cuda=torch.version.cuda,nccl=torch.cuda.nccl.version(),
    transformers=transformers.__version__,accelerate=accelerate.__version__,defaults=defaults,A1=test(1),A2=test(2),scope='CPU, supplied masks only, no live rollout')
print(json.dumps(out,indent=2))
