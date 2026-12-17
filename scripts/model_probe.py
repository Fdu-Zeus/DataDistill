"""Exact HF text backbone loading on one student GPU + two teacher GPUs. No optimizer."""
from collections import Counter
import hashlib,json,math,os,sys,time,resource
from pathlib import Path
import torch,transformers
from safetensors import safe_open
from transformers import Qwen3_5ForCausalLM,AutoTokenizer
assert Path('manifests/model_files.json').is_file()
assert sys.argv[1] in ('both','2B','9B')
torch.cuda.init()
assert torch.cuda.device_count()>=3
torch.manual_seed(42)
def inspect_checkpoint(path):
    kinds=Counter()
    for file in path.glob('*.safetensors'):
        with safe_open(file,framework='pt',device='cpu') as s:
            for k in s.keys():
                cat='vision' if 'visual.' in k else 'mtp' if 'mtp.' in k else 'language'
                kinds[cat]+=math.prod(s.get_slice(k).get_shape())
    return dict(kinds)
tools=[{'type':'function','function':{'name':'run_python','description':'Run Python.','parameters':{'type':'object','properties':{'code':{'type':'string'}},'required':['code']}}}]
prompt=[{'role':'user','content':'Inspect a file using Python.'}]
history=prompt+[{'role':'assistant','content':'','tool_calls':[{'type':'function','function':{'name':'run_python','arguments':{'code':'print(df["x"])'}}}]},{'role':'tool','content':"KeyError: 'x'"}]
r={'torch':torch.__version__,'transformers':transformers.__version__,'cuda':torch.version.cuda,'models':{}}
tokens={}; vocab={}
for k in ['2B','9B']:
    path=Path('cache/Qwen3.5-'+k)
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
    def render(msg,**kw):
        return tok.apply_chat_template(msg,tools=tools,tokenize=True,return_dict=False,add_generation_prompt=True,**kw)
    tokens[k]=render(history,enable_thinking=False)
    vocab[k]=tok.get_vocab()
    assert 'KeyError' in tok.decode(tokens[k])
    r['models'][k]=dict(counts=inspect_checkpoint(path),tokenizer_size=len(tok),pad=tok.pad_token_id,im_end=tok.eos_token_id,
        template_sha256=hashlib.sha256(tok.chat_template.encode()).hexdigest(),default_matches_disabled=render(prompt)==render(prompt,enable_thinking=False),
        probe_context_tokens=len(tokens[k]),input_ids_sha256=hashlib.sha256(json.dumps(tokens[k]).encode()).hexdigest())
    print(k,r['models'][k])
assert vocab['2B']==vocab['9B'] and tokens['2B']==tokens['9B']
r.update(vocab_equal=True,tool_history_ids_equal=True)
keep=[]; ids=torch.tensor([tokens['2B']])
for k in (['2B','9B'] if sys.argv[1]=='both' else [sys.argv[1]]):
    t=time.monotonic();path=Path('cache/Qwen3.5-'+k)
    devices=[0] if k=='2B' else [1,2]
    conf=json.loads((path/'config.json').read_text())['text_config']
    layers=conf['num_hidden_layers']
    dm={'':0} if k=='2B' else {'model.embed_tokens':1,'model.rotary_emb':1,'model.norm':2,'lm_head':2,
        **{'model.layers.'+str(i):1 if i<layers//2 else 2 for i in range(layers)}}
    for d in devices:
        torch.cuda.reset_peak_memory_stats(d)
    model,info=Qwen3_5ForCausalLM.from_pretrained(path,dtype=torch.bfloat16,device_map=dm,
        trust_remote_code=False,local_files_only=True,attn_implementation='sdpa',output_loading_info=True)
    if k=='9B':model.requires_grad_(False)
    model.eval()
    stats=r['models'][k]
    counts=Counter()
    for p in model.parameters():counts[str(p.device)]+=p.numel()
    stats.update(loaded=sum(counts.values()),by_device=dict(counts),trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                 eos_config=model.config.eos_token_id,language_vocab=model.config.vocab_size,load_seconds=time.monotonic()-t,
                 missing=len(info.get('missing_keys',[])),unexpected=len(info.get('unexpected_keys',[])),mismatched=len(info.get('mismatched_keys',[])))
    print(k,stats,flush=True)
    assert stats['loaded']==stats['counts']['language'] and not stats['missing'] and not stats['mismatched']
    assert stats['trainable']==(0 if k=='9B' else stats['loaded'])
    assert all(p.device.type=='cuda' and p.device.index in devices for p in model.parameters())
    with torch.inference_mode():
        t=time.monotonic()
        y=model(input_ids=ids.to(devices[0]),use_cache=False,logits_to_keep=2).logits
        assert torch.isfinite(y).all() and y.shape==(1,2,248320)
        stats.update(logits_shape=list(y.shape),finite=True,forward_seconds=time.monotonic()-t)
        if k=='2B':
            t=time.monotonic()
            x=model.generate(ids.to(0),attention_mask=torch.ones_like(ids,device=0),max_new_tokens=8,
                 do_sample=False,eos_token_id=[248044,248046],pad_token_id=248044,use_cache=True)
            stats.update(generated=int(x.shape[1]-ids.shape[1]),generation_seconds=time.monotonic()-t)
    stats['peak_mib']={str(d):round(torch.cuda.max_memory_allocated(d)/2**20,2) for d in devices}
    stats['reserved_mib']={str(d):round(torch.cuda.max_memory_reserved(d)/2**20,2) for d in devices}
    keep.append(model)
    print('PASS',k,stats)
r['maxrss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
Path('runs/p0/probe_'+sys.argv[1]+'.json').write_text(json.dumps(r,indent=2))
