"""R1 teacher loader with a second explicit pair of logical devices. Probe uses P2 train-only tasks."""
import sys,os,time,subprocess
from pathlib import Path
D=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(Path.cwd()/'scripts'))
from corpus import *
if __name__=='__main__' and len(sys.argv)==1:
    begin=time.time()
    save(D/'control/probe_begin.json',dict(start=begin,devices=[1,2,6,7]))
    procs=[subprocess.Popen([sys.executable,'-u',__file__,str(i)]) for i in [1,6]]
    exits=[p.wait() for p in procs]
    assert exits==[0,0]
    serial=read(D/'control/serial.json')
    a,b=[read(D/f'control/parallel{i}.json') for i in [1,6]]
    dt=max(a['end'],b['end'])-min(a['start'],b['start'])
    gain=serial['seconds']/dt
    ok=all(v['same'] for v in [serial,a,b]) and gain>1.12 and (dt/2+max(a['setup'],b['setup'])/128)<serial['seconds']/2
    save(D/'control/probe_result.json',dict(start=begin,end=time.time(),serial=serial,parallel=[a,b],parallel_seconds=dt,speedup=gain,accept=ok))
    print('probe result',ok,gain)
    sys.exit(0)
from engine import *
def load_pair(first):
    k='9B';source=None;second=first+1;assert first in (1,6)
    t=time.monotonic();teacher=k=='9B';path=source or model_path(k)
    if not teacher:dm={'':0}
    else:
        n=read(path/'config.json')['text_config']['num_hidden_layers']
        dm={'model.embed_tokens':first,'model.rotary_emb':first,'model.norm':second,'lm_head':second,
            **{f'model.layers.{i}':first if i<n//2 else second for i in range(n)}}
    model,detail=Qwen3_5ForCausalLM.from_pretrained(path,local_files_only=True,trust_remote_code=False,
        attn_implementation='sdpa',device_map=None,dtype=torch.bfloat16,output_loading_info=True)
    assert all(p.device.type=='cpu' for p in model.parameters())
    if teacher:
        from accelerate import dispatch_model
        for dev in (first,second):
            with torch.cuda.device(dev):
                for name,target in dm.items():
                    if target==dev:model.get_submodule(name).to(dev)
                torch.cuda.synchronize(dev)
        model=dispatch_model(model,device_map=dm,main_device=first)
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

def signature(v):
    return [v['input_ids'],v['roles'],v['success'],v['grade_method'],v['stats']['python_calls'],v['stats']['python_errors'],v['stats']['stop_reason'],[(c.get('rc'),c.get('output')) for ev in v['trace'] for c in ev['calls']]]
if __name__=='__main__':
    first=int(sys.argv[1])
    p=read('configs/formal.json')
    ref=[v for v in events(R/'runs/p2'/p['smoke_run']/'records.jsonl') if v['who']=='teacher']
    c=Corpus();c.load('train');seed_all();tok=tokenizer();t=load_pair(first)
    assert weights_hash(t)==p['teacher_hash']
    setup=time.time()-read(D/'control/probe_begin.json')['start']
    def process(inds,out):
        start=time.time();same=True;generated=0
        for j in inds:
            v=c.run('train',ref[j]['task_id'],t,tok,42+j,False,1280,10,score=True)
            generated+=v['stats']['generated_tokens']
            same=bool(same and signature(v)==signature(ref[j]))
        end=time.time()
        save(D/'control'/out,dict(first=first,setup=setup,start=start,end=end,seconds=end-start,same=same,generated=generated))
    (D/f'control/ready{first}').touch()
    while not all((D/f'control/ready{i}').exists() for i in (1,6)):time.sleep(.2)
    if first==1:process([0,1],'serial.json')
    while not (D/'control/serial.json').exists():time.sleep(.1)
    process([0] if first==1 else [1],f'parallel{first}.json')
