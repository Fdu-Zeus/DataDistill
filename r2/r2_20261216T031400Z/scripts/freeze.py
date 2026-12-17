"""One-time R2 freeze and explicit transfer of verified R1 terminal states."""
from r2base import *
import importlib.metadata
assert now()<end and not (D/'plan.json').exists()
assert sha('configs/formal.json')==sha(R1/'plan.json')==H1
assert sha('runtime_budget.json')=='caf3a5126d4408aa3ca7fe472c69a3be8ce5232e723453323590ab7f47f50832'
for k,v in p1['hashes'].items():assert sha(k)==v,k
disk=shutil.disk_usage(D).free
assert disk>300*1024**3
versions={k:importlib.metadata.version(k) for k in ['torch','transformers','accelerate','safetensors','numpy']}
import torch,transformers
versions['torch_wheel']=versions['torch']
versions.update(torch=torch.__version__,transformers=transformers.__version__)
print('runtime',versions)
assert versions['torch']=='2.8.0+cu128' and versions['transformers']=='5.8.1' and torch.version.cuda=='12.8'
assert p1['n']==64 and p1['seed']==42 and p1['max_tokens']==4096 and p1['max_turns']==10 and p1['eval_count']==492
assert p1['lr']==2e-6 and p1['micro_batch']==1 and p1['accumulation']==2 and p1['loss']['opd']=='reverse_KL'
parents={g:read(D/'control'/('parent_'+g+'.json')) for g in A}
for g,a in parents.items():
    f=Path(a['path']);assert a['cursor']==64 and a['settings_verified'] and a['pending']==0 and a['old']==OLD
    assert a['parent_plan']==H1 and a['group']==g and a['bf16']==a['training']['student_after']
    assert f.stat().st_mtime_ns==a['mtime_ns'] and f.stat().st_size==a['bytes']
    assert a['consumed']==a['training']['exposures'] and a['step']==a['training']['steps']
assert read(D/'infra.json')['ok']
q=read(D/'control/probe_result.json')
assert q['accept'] and q['end']-q['start']<900 and all(y['same'] for y in [q['serial']]+q['parallel'])
ids=read(D/'manifests/candidates.json')
diag=read(D/'manifests/diagnostic.json')
assert ids[:64]==p1['ids'] and len(set(ids))==len(ids)==1305 and len(set(diag))==len(diag)==64 and not set(diag)&set(ids)
assert read(D/'manifests/r2_data_audit.json')['prefix_ok']
for k in ['dev','test']:
    assert p1['eval_ids'][k]==read('manifests/'+k+'_ids.json') and not set(p1['eval_ids'][k])&set(ids+diag)
atomic(D/'manifests/eval_ids.json',p1['eval_ids'],True)
files=[D/'origin.json',D/'infra.json',D/'control/probe_result.json',*sorted((D/'control').glob('parent_*.json')),*sorted((D/'manifests').glob('*.json'))]
for k in 'watch control r2base budget r2state worker safeenv parent pair r2infra r2data sandbox_tests r2analysis freeze'.split():
    path=D/'scripts'/(k+'.py');compile(path.read_bytes(),str(path),'exec');files.append(path)
metadata={str(k.relative_to(ROOT)):sha(k) for k in files}
tm={g:dict(rollout=a['training']['rollout_seconds']/64,update=a['training']['update_seconds']/64) for g,a in parents.items()}
p=dict(run=D.name,freeze_time=iso(now()),parents=parents,parent_plan=H1,parent_run=OLD,route='resume',start=64,
    deadline=end,free_bytes=disk,prior_budget_sha=sha('runtime_budget.json'),files=metadata,versions=versions,
    student_rev='15852e8c16360a2fea060d615a32b45270f8a8fc',teacher_rev='c202236235762e1c871ad0ccb60c8ee5ba337b9a',
    trl='89c004d654083c4df565d0bb6200c5a31dcf4d60',trainable=1881825088,teacher_frozen=8953803264,
    settings={k:p1[k] for k in ['seed','student','teacher','max_tokens','max_turns','groups','eval_count','lr','micro_batch','accumulation',
            'save_every','eval_ids','optimizer','decoding','max_python_calls','tool_output_chars','loss','teacher_hash','student_hash']},
    seed_rule='42+zero-based global candidate position, greedy evaluation seed 42',
    masks={'B1':'CE roles>0 after graded teacher success and successful Python call',
           'A1':'sample current actor, reverse KL roles==1','A2':'sample current actor, reverse KL roles>0'},
    changed=['run, storage, parent import, absolute budget','candidate order extended, stages and timing gates','B1 independent frozen replica pair and sorted disk replay',
             'sandbox generic dependencies prewarmed and failure diagnostics','atomic rolling snapshots','cross-round and diagnostic analysis'],
    dual=True,demo_speedup=min(1.65,q['speedup']),initial_seconds=tm,save_initial=84.45,switch_initial=240,
    levels=list(range(80,len(ids)+1,16)),milestones=[192,320,448,512],target=512,
    stopping='Prefer fixed common milestones (merge 384/480 to limit checkpoint IO), then +64. If limited use largest feasible 16-multiple prefix. Require estimate plus evaluation and safety to fit. No score-based actions. Fall back to latest common.',
    eval_reserve=19800,safety=4500,checkpoint='first new update, each 8 new updates per group, shared stage boundary and protected latest common',
    tail='R1 committed tails remain final. All groups apply any single pending sample once only at the common stage boundary.',
    recovery='Single logged HAMI accounting restart per training group. Same-plan and same-group state. Archive orphans, cache fixed demonstrations, no duplicate committed updates.',
    failure='environment only for R1 episode sandbox infra/trusted grader exceptions; exclude env during training, report separately. No eval retries. All other failures including code or limits retained.',
    stats=dict(seed=42,draws=5000,unit='paired source cluster',confidence=.95,primary='four-way valid intersection test retest, also full conservative',
        comparison='eight-way valid intersection R1 vs R2 paired by task',dev='separate',diagnostic='after 492 choose max 0/16/32/64 using 115% of slower overall or last group wall and actual setup costs, plus safety'))
atomic(D/'plan.json',p,True)
h=sha(D/'plan.json')
with (D/'plan.sha256').open('x') as f:f.write(h+'\n')
import importlib,r2base
base=importlib.reload(r2base)
for g in A:
    atomic(D/'control'/('import_'+g+'.json'),dict(group=g,plan=h,old_plan=H1,old=OLD,entry=base.initial(g),
        parent_report_sha=sha(D/'control'/('parent_'+g+'.json')),allowed_changes=p['changed'],validated=True),True)
base.verify()
from budget import forecast
z=forecast([192,320,384,448,480,512,544,576])
decision('frozen',plan=h,target=512,old=OLD,route='resume')
progress('all','frozen',[],plan=h,run=D.name,target=512)
print('verified',versions,'hours direct forecast',[(a['n'],round(a['estimate']/3600,2)) for a in z])
