"""P2. One offline step and one OPD step. Checkpoint tested after process exit."""
import sys,os,subprocess
from corpus import *
run=os.environ['OPD_RUN']
D=R/'runs/p2'/run
if len(sys.argv)==1:
    D.mkdir()
    for x in ('demo','opd','restore'):
        subprocess.run([sys.executable,'-u',__file__,x],check=True)
    sys.exit(0)
from engine import *
mode=sys.argv[1]
ids=['0001_170_1170198_qa_3','0001_243_1243037_qa_1','0001_354_1354131_qa_1']
cap=1280;turns=10
def state(label,**kw):
    info(label,kw)
    save(D.parent/'state.json',dict(stage=label,run=run,at=time.time(),**kw))
def model_sample(who,i,sample,seed):
    state('episode',who=who,id=i)
    m=t if who=='teacher' else s
    a=c.run('train',i,m,tok,seed,sample,cap,turns)
    a.update(policy_step=0,who=who)
    append(D/'records.jsonl',a)
    assert not a['stats']['env_failure'],a['stats']
    return a
def tensor_hash(x):
    h=hashlib.sha256()
    for q in x.detach().flatten().split(8*1024*1024):
        h.update(memoryview(q.contiguous().view(torch.uint8).cpu().numpy()))
    return h.hexdigest()
def opt_hash(o):
    return [tensor_hash(o.opt.state[m][k]) for m in o.master for k in ('exp_avg','exp_avg_sq')]
if __name__=='__main__':
    assert (R/'runs/p1/verified.log').is_file()
    assert len(read(R/'runs/p2/kernel_pass.json'))==4
    assert 'OK' in (R/'runs/p1/episodes_final.log').read_text() and read(R/'runs/p1/sandbox_v2.log')['ok']
    start=time.monotonic()
    c=Corpus();c.load('train')
    seed_all();state('loading')
    tok=tokenizer();s=load_model('2B');t=load_model('9B')
    state('hashing_before')
    hs=weights_hash(s);ht=weights_hash(t);load=time.monotonic()-start
    save(D/(mode+'_load.json'),dict(student=hs,teacher=ht,seconds=load))
    if mode=='demo':
        state('teacher_demo')
        demos=[]
        for j,i in enumerate(ids):
            demos.append(model_sample('teacher',i,False,42+j))
            if j>=1 and any(v['success'] and v['stats']['python_calls'] for v in demos):break
        demo=next((r for r in demos if r['success'] and r['stats']['python_calls']),None)
        assert demo,'No verified teacher demonstration'
        e=Engine(s,t,'B1')
        state('B1_backward')
        b=e.update([demo],verify=True)
        save(D/'b1_update.json',b)
        assert weights_hash(t)==ht and all(not p.requires_grad and p.grad is None for p in t.parameters())
        assert weights_hash(s)!=hs
        sys.exit(0)
    assert read(D/'demo_load.json')['student']==hs and read(D/'demo_load.json')['teacher']==ht
    if mode=='opd':
        state('student_sampling')
        a=[model_sample('student',ids[j],True,42+j) for j in range(2)]
        if not any(r['stats']['turns']>1 and r['stats']['python_calls']>=1 and r['stats']['observation_tokens'] for r in a):
            a.append(model_sample('student',ids[2],True,44))
        assert any(r['stats']['turns']>1 and r['stats']['python_calls']>=1 and r['stats']['observation_tokens'] for r in a)
        for r in a:
            assert r['roles'].count(1)==r['stats']['first_turn_tokens']
            for ev in r['trace']:
                assert all(j==ev['turn'] for j in r['roles'][ev['start']:ev['end']])
                if ev.get('context_end'):assert not any(r['roles'][ev['end']:ev['context_end']])
        ev=[model_sample('greedy',ids[0],False,42)]
        state('optimizer_init');e=Engine(s,t,'A2')
        state('A2_backward')
        result=e.update(a,verify=True)
        save(D/'update.json',result)
        state('updated',loss=result['loss'],norm=result['grad_norm'],peak=result['peak_mib'])
        hs2=weights_hash(s);assert hs!=hs2
        stored=opt_hash(e)
        folder=R/'checkpoints'/('smoke_'+run)
        state('checkpoint_save')
        ck=e.checkpoint(folder,dict(ids=ids,consumed=len(a),seed=42,cap=cap,turns=turns,group='A2'))
        info('saved',ck)
        test_rng=[random.random(),float(np.random.rand()),float(torch.rand(1)),float(torch.rand(1,device=0))]
        assert weights_hash(t)==ht and all(not p.requires_grad and p.grad is None for p in t.parameters())
        save(D/'saved.json',dict(student_before=hs,student_after=hs2,teacher=ht,ck=ck,moments=stored,rng=test_rng,master=[tensor_hash(x) for x in e.master]))
        state('persisted')
        sys.exit(0)
    assert mode=='restore'
    saved=read(D/'saved.json');assert hs==saved['student_before'] and ht==saved['teacher']
    ck,stored,test_rng,hs2=saved['ck'],saved['moments'],saved['rng'],saved['student_after']
    state('checkpoint_reload')
    t0=time.monotonic()
    with torch.no_grad():
        for p in s.parameters():p.zero_()
    e=Engine(s,t,'A2');extra=e.restore(ck['path'])
    assert e.step==1 and extra['ids']==ids and e.sched.last_epoch==1
    assert test_rng==[random.random(),float(np.random.rand()),float(torch.rand(1)),float(torch.rand(1,device=0))]
    assert weights_hash(s)==hs2 and stored==opt_hash(e)
    ck.update(restore_validate_s=time.monotonic()-t0,rng_match=True,moments_match=True,actor_match=True)
    assert saved['master']==[tensor_hash(x) for x in e.master]
    ck.update(master_match=True,fresh_process=True,restore_validate_s=time.monotonic()-t0)
    save(D/'recovery.json',ck)
    rows=events(D/'records.jsonl')
    a,ev,demos=([r for r in rows if r['who']==who] for who in ('student','greedy','teacher'))
    b=read(D/'b1_update.json');result=read(D/'update.json')
    load=max(read(D/(m+'_load.json'))['seconds'] for m in ('opd','restore','demo'))
    state('teacher_frozen_check')
    ht2=weights_hash(t)
    assert ht2==ht and all(not p.requires_grad and p.grad is None for p in t.parameters())
    summary=dict(run=run,ids=ids,cap=cap,turns=turns,time_s=time.monotonic()-start,
        load_and_verify_s=load,checkpoint=ck,student_before=hs,student_after=hs2,teacher_before=ht,teacher_after=ht2,
        a2_step_s=result['update_seconds'],b1_step_s=b['update_seconds'] if b else None,
        a2_valid=result['loss_tokens'],eval_seconds=[r['stats']['wall_seconds'] for r in ev],
        teacher_seconds=[r['stats']['wall_seconds'] for r in demos],student_seconds=[r['stats']['wall_seconds'] for r in a],
        teacher_successes=sum(x['success'] for x in demos),**peaks())
    for key in ('peak_mib','reserved_mib'):
        summary[key]=list(map(max,zip(summary[key],b[key],result[key])))
    summary['host_max_rss_mib']=max(x['host_max_rss_mib'] for x in (summary,b,result))
    summary['time_s']=time.time()-int(run.split('_')[-1])
    save(D/'summary.json',summary);state('complete',seconds=summary['time_s'])
    print(json.dumps(summary))
