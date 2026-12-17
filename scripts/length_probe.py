"""Training-only, balanced length diagnostics. Never choose a cap from grades or held-out tasks."""
from corpus import *
from math import ceil
from statistics import mean
import sys
from collections import Counter
run=os.environ['OPD_RUN']
D=R/'runs/p2'/run
limit=4096
levels=['easy','medium','hard']
devs=[0,3,4,5,6,7]
def quant(v,q):
    return sorted(v)[ceil(q*len(v))-1]
def select(c,excluded):
    rng=random.Random(7142)
    pool=c.order(7142)
    seen=set()
    for kind in levels:
        count=0
        for i in pool:
            v=c.m[i]
            if i not in excluded and v['difficulty']==kind and v['cluster'] not in seen:
                seen.add(v['cluster']);count+=1
                yield i
                if count==6:break
        assert count==6

def capture(dev,meta):
    from engine import torch,load_model,tokenizer,seed_all,model_path,weights_hash,Qwen3_5ForCausalLM
    c=Corpus();c.load('train')
    seed_all();tok=tokenizer()
    teacher=dev==1
    if teacher:
        model=load_model('9B')
        assert weights_hash(model)==meta['teacher']
    else:
        with torch.cuda.device(dev):
            model=Qwen3_5ForCausalLM.from_pretrained(model_path('2B'),local_files_only=True,trust_remote_code=False,
                attn_implementation='sdpa',device_map=None,dtype=torch.bfloat16).eval().to(dev)
            assert weights_hash(model)==meta['student']
    info('probe_device',dev,'ready')
    for j,i in enumerate(meta['ids']):
        if j%6!=(0 if teacher else devs.index(dev)):continue
        for who in (['teacher'] if teacher else ['sample','greedy']):
            if time.time()>float(os.environ['OPD_STOP'])-120:raise TimeoutError
            seed=42+j if who!='greedy' else 42
            a=c.run('train',i,model,tok,seed,who=='sample',limit,10,score=who!='sample')
            a.update(who=who,device=dev,policy_step=0,difficulty=c.m[i]['difficulty'])
            a['suffix']=len(a['roles'])-a['stats']['prompt_tokens']
            assert a['suffix']==a['stats']['generated_tokens']+a['stats']['observation_tokens']<=limit
            append(D/f'device_{dev}.jsonl',a)
            info(who,dev,i,'suffix',a['suffix'],'non_target',a['stats']['observation_tokens'])
def stress(meta):
    from engine import torch,load_model,tokenizer,seed_all,weights_hash,Engine,peaks
    c=Corpus();c.load('train');tok=tokenizer()
    r=read(D/'lengths.json');cap=r['selected']
    rows=[v for v in events(D/'records.jsonl') if v['who']=='sample' and not v['stats']['env_failure']]
    order=sorted(rows,key=lambda x:len(x['roles']),reverse=True)[:2]
    seed_all()
    s=load_model('2B');t=load_model('9B')
    assert weights_hash(s)==meta['student'] and weights_hash(t)==meta['teacher']
    e=Engine(s,t,'A2')
    times=[]
    for v in order:
        if v['suffix']>cap or v['stats']['token_limit'] and cap<limit:
            v=c.run('train',v['task_id'],s,tok,v['stats']['seed'],True,cap,10,score=False)
        assert not v['stats']['env_failure']
        begin=time.monotonic()
        loss,n=e.backward(v,0.5)
        assert n==v['stats']['generated_tokens']
        st=dict(id=v['task_id'],seq=len(v['roles']),suffix=len(v['roles'])-v['stats']['prompt_tokens'],
                loss=loss,valid=n,seconds=time.monotonic()-begin)
        info('long_backward',st);times.append(st)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in s.parameters())
    assert all(not p.requires_grad and p.grad is None for p in t.parameters())
    assert e.step==0 and not e.opt.state
    save(D/'stress.json',dict(backward=times,steps=e.step,**peaks()))
def analyze(allrows):
    good=[v for v in allrows if not v['stats']['env_failure']]
    assert len(allrows)==39 and len(good)>=35
    def summary(rows):
        lens=[a['suffix'] for a in rows];stats=[v['stats'] for v in rows]
        assert lens
        return dict(n=len(lens),p50=quant(lens,.5),p90=quant(lens,.9),p95=quant(lens,.95),maximum=max(lens),
            avg=mean(lens),gen=mean(s['generated_tokens'] for s in stats),obs=mean(s['observation_tokens'] for s in stats),
            fraction=sum(s['observation_tokens'] for s in stats)/sum(lens),wall=mean(s['wall_seconds'] for s in stats),
            wall_p90=quant([s['wall_seconds'] for s in stats],.9),tools=mean(s['python_calls'] for s in stats),
            turns=mean(s['turns'] for s in stats),long=sum(l>1280 for l in lens),cap_hits=sum(s['token_limit'] for s in stats),
            stopped=dict(Counter(s['stop_reason'] for s in stats)))
    result={'all':summary(good)}
    for k in ('sample','teacher','greedy'):
        result[k]=summary([v for v in good if v['who']==k])
    for k in levels:result[k]=summary([v for v in good if v['difficulty']==k])
    # P95 of the pooled, difficulty-balanced sample plus 12.5%, also cover each mode's P90.
    candidate=max([1280,result['all']['p95']*1.125]+[result[k]['p90'] for k in ('sample','teacher','greedy')])
    cap=min(limit,ceil(candidate/256)*256)
    result.update(selected=cap,limit=limit,excluded_faults=len(allrows)-len(good),
        residual=sum(a['suffix']>cap or a['stats']['token_limit'] for a in good),
        long_with_answer=sum(a['suffix']>1280 and a['stats']['answered'] for a in good))
    save(D/'lengths.json',result)
    info('chosen_cap',cap,'overall',result['all'])
def main():
    if len(sys.argv)==1:
        D.mkdir()
        old=[j for j in read('runtime_budget.json')['jobs'] if j['probe']=='p2' and j['exit_code']==0][-1]
        smoke=read(R/'runs/p2'/old['tag']/'summary.json')
        ids=list(select(Corpus(),smoke['ids']))
        meta=dict(ids=ids,smoke=old['tag'],teacher=smoke['teacher_before'],student=smoke['student_before'])
        save(D/'inputs.json',meta)
        save(D.parent/'state.json',dict(run=run,stage='length_sampling',at=time.time()))
        def cmd(k):return [sys.executable,'-u',__file__,str(k)]
        workers=[]
        for d in [1]+devs:
            workers.append(subprocess.Popen(cmd(d)))
            time.sleep(2)
        codes=[w.wait() for w in workers]
        assert not any(codes),codes
        rows=[v for d in devs+[1] for v in events(D/f'device_{d}.jsonl')]
        for k in ('sample','greedy'):assert set(ids)=={v['task_id'] for v in rows if v['who']==k}
        for row in rows:append(D/'records.jsonl',row)
        analyze(rows)
        save(D.parent/'state.json',dict(run=run,stage='length_backward',at=time.time()))
        subprocess.run(cmd('stress'),check=True)
        save(D.parent/'state.json',dict(run=run,stage='length_pass',at=time.time()))
    elif sys.argv[1]=='stress':stress(read(D/'inputs.json'))
    else:capture(int(sys.argv[1]),read(D/'inputs.json'))
if __name__=='__main__':main()
