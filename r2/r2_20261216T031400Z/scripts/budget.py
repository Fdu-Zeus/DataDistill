"""R2 time-only decisions. Denominators count all candidates including failures."""
from r2base import *
def avg(v,default=0):
    return sum(v)/len(v) if v else default
def rate(obs,prior):
    # 16 R1 pseudo-observations, upweight persistent slowdowns in the newest 32 tasks.
    m=(sum(obs)+16*prior)/(16+len(obs))
    last=(sum(obs[-32:])+8*prior)/(8+len(obs[-32:]))
    return max(m,.45*m+.55*last) if len(obs)>=8 else m
def refresh(g,i,rec,update=0):
    s=rec['stats']
    append(D/'logs'/('samples_'+g+'.jsonl'),dict(at=now(),i=i,sec=s['wall_seconds'],valid=rec['eligible'],
        err=s['env_failure'],generated=s['generated_tokens'],turns=s['turns'],update=update))
def rates():
    times={};summary={}
    for g in A:
        hist={v['i']:v for v in lines(D/'logs'/('samples_'+g+'.jsonl'))}
        rec=list(hist.values())
        t=rate([v['sec'] for v in rec],P['initial_seconds'][g]['rollout'])
        s=rate([v['update'] for v in rec],P['initial_seconds'][g]['update'])
        summary[g]=dict(n=len(rec),accepted=sum(v['valid'] for v in rec),env=sum(v['err'] for v in rec),
              generated=sum(v['generated'] for v in rec),rollout=t,update=s,recent=avg([v['sec'] for v in rec[-16:]]))
        times[g]=(t,s)
    ck=lines(D/'logs/checkpoints.jsonl')
    save=rate([v['seconds'] for v in ck[-18:]],P['save_initial'])
    loads=lines(D/'logs/loads.jsonl')
    load=rate([v['seconds'] for v in loads[-12:] if v['mode']=='train'],P['switch_initial'])
    return times,summary,save,load
def forecast(levels,active=None,cursor=None):
    t,summary,save,load=rates()
    cursors={g:latest(g)['cursor'] for g in A}
    if active in A:cursors[active]=cursor
    remaining=end-now()
    n0=common()['n']
    # Only teacher rows actually on disk count as cached.
    cached=set(int(f.stem) for f in (D/'train/B1/cache').glob('[0-9]*.json'))
    ck=lines(D/'logs/checkpoints.jsonl')
    speed=read(D/'control/speed.json',{'factor':P['demo_speedup']})['factor'] if P['dual'] else 1.
    options=[]
    for n in levels:
        secs={};snaps=0;switches=0
        for g in A:
            left=max(0,n-cursors[g]);demos=left
            if g=='B1':demos=sum(i not in cached for i in range(cursors[g],n))
            secs[g]=demos*t[g][0]/(speed if g=='B1' else 1)+left*t[g][1]
            if left:
                switches+=int(g!=active)
                if g=='B1' and P['dual'] and demos:switches+=1
                snaps+=1+left*(.66 if g=='B1' else 1)/16
        compute=sum(secs.values());overhead=load*switches+snaps*save
        estimate=compute+overhead
        required=estimate+P['eval_reserve']+P['safety']
        options.append(dict(n=n,compute_by_group=secs,switches=switches,saves=snaps,overhead=overhead,
                       estimate=estimate,required=required,remaining_after=remaining-required,fit=remaining>required))
    log=dict(remaining=remaining,common=n0,cursors=cursors,active=active,sample_metrics=summary,
        save_seconds=save,switch_seconds=load,speedup=speed,cache_count=len(cached),options=options,
        eval_reserve=P['eval_reserve'],safety=P['safety'],save_count=len(ck))
    decision('timing',**log)
    atomic(D/'control/forecast.json',log)
    return options
def should_stop(g,cursor,n,force=False):
    if now()>=end-P['eval_reserve']-P['safety']-300:return True
    k=cursor-P['start']
    if force or k in (8,16,32) or k%16==0:
        z=forecast([n],g,cursor)[0]
        if common()['n']>P['start'] and z['remaining_after']< -300:
            return True
    return False
