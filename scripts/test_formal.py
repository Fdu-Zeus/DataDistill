"""CPU-only orchestration test. No model libraries, credentials, datasets or real runs.

Run: python -X utf8 -B test_formal.py
"""
import contextlib
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
GROUPS = ['B0', 'B1', 'A1', 'A2']
TRAIN = [f'fake_{i:02d}' for i in range(12)]
EVAL = dict(dev=['d0','d1','d2'], test=['t0','t1','t2','t3'])
REPORTS = ['FINAL_REPORT.md','EXPERIMENT_AUDIT.md','FAILURE_ANALYSIS.md','INTERVIEW_TECHNICAL_NOTES.md']


def module(name):
    spec = importlib.util.spec_from_file_location('_simulate_' + name, HERE/(name+'.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read(p):
    return json.loads(Path(p).read_bytes())


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(p,d):
    p.parent.mkdir(exist_ok=True, parents=True)
    p.write_text(json.dumps(d), encoding='utf-8')


def events(p):
    return [json.loads(x) for x in p.read_bytes().splitlines() if x.strip()] if p.exists() else []


class Interrupted(Exception):
    pass


class Parameter:
    def __init__(self,value=0):
        self.value = value
        self.grad = None
        self.requires_grad = False

    def to(self,dtype):
        return self

    def copy_(self,x):
        self.value = x.value


class Model:
    def __init__(self,kind):
        self.kind = kind
        self.weight = Parameter()

    def parameters(self):
        return [self.weight]

    def named_parameters(self):
        return [('weight', self.weight)]

    def save_pretrained(self,p,**kwargs):
        save(p/(self.kind+'.json'), self.weight.value)


class Corpus:
    def __init__(self):
        self.ids = dict(train=TRAIN, **EVAL)
        self.cache = {}

    def load(self,k,final=False):
        assert k=='train' or final
        self.cache[k] = {}

    def order(self):
        return ['smoke']+TRAIN

    def run(self,k,i,m,tok,seed,sample,cap,turns,score=True):
        assert k in self.cache and (cap,turns)==(64,3)
        ix = self.ids[k].index(i)
        teacher = m.kind=='9B'
        if k=='train':
            assert sample != teacher and score == teacher and seed==42+ix
        else:
            assert not teacher and not sample and score and seed==42
        failure = k=='train' and ix==9
        calls = 0 if teacher and ix==7 else 1
        stats = dict(env_failure=failure,wall_seconds=.01,cpu_seconds=.001,tool_seconds=.002,
                     python_calls=calls,python_errors=0,tool_calls=calls,invalid_tool_calls=0,
                     recovery_eligible=False,corrected=False,invalid_output=False,
                     timeout=False,stop_reason='submitted',submitted=True,answered=True,
                     token_limit=False,turn_limit=False,generated_tokens=3,total_tokens=6)
        return dict(task_id=i,source='s'+str(ix//2),cluster='c'+str(ix//2),stats=stats,
                    success=(not failure and ix!=5) if score else None,
                    grade_method='mock' if score else 'not_scored',
                    roles=[0,1,1,0,2,0],sample_version=m.weight.value)


class Sim:
    def __init__(self,root,failures=()):
        self.root = root
        self.faults = list(failures)
        self.dir = root/'runs/p3/p3_1'
        self.restores = []
        self.calls = []
        self.trace = []
        self.plan = dict(max_tokens=64,max_turns=3,n=len(TRAIN),groups=GROUPS,ids=TRAIN,
                         smoke_excluded=['smoke'],eval_ids=EVAL,eval_count=28,
                         fits=True,seed=42,forecast_seconds=600,lr=.001,
                         student_hash='2B:0',teacher_hash='9B:0',demo_block=5,
                         accumulation=2,save_every=2,
                         seconds=dict.fromkeys(['eval_episode','student','teacher','sft_step',
                                                'opd_step','setup','checkpoints','evaluation','reserve','save'],1))
        (root/'runs/p3').mkdir(parents=True)
        (root/'reports').mkdir()
        p=root/'configs/formal.json'
        save(p,self.plan)
        for g in GROUPS:
            save(p.with_name(g+'.json'),dict(base=digest(p)))
        for split,ids in EVAL.items():
            save(root/'manifests'/(split+'_ids.json'),ids)

    def append(self,p,d):
        with p.open('a',encoding='utf-8') as f:
            f.write(json.dumps(d)+'\n')
        if self.faults and self.faults[0]==(p.name,len(events(p))):
            self.faults.pop(0)
            raise Interrupted(p.name)

    def mocks(self):
        sim = self
        class Engine:
            def __init__(self,s,t,g,lr):
                self.s,self.t,self.g,self.step = s,t,g,0
                assert lr==sim.plan['lr']

            def checkpoint(self,p,extra):
                assert self.s.weight.value==self.step
                save(p/'state.pt',dict(extra=extra,step=self.step,group=self.g,
                                       names=['weight'],master=[self.s.weight.value]))
                return dict(step=self.step)

            def restore(self,p):
                payload=read(p)
                self.s.weight.value=self.step=payload['step']
                x=payload['extra']
                sim.restores.append((self.g,self.step,x['cursor'],x['consumed']))
                return x

            def update(self,batch,verify=False):
                assert verify==(self.step==0)
                assert self.s.weight.value==self.step and self.t.weight.value==0
                assert all(not r['stats']['env_failure'] for r in batch)
                if self.g=='B1':
                    demos=events(sim.dir/'B1_demos.jsonl')
                    assert len(demos) in (5,10,12)
                    assert all(r in demos and r['sample_version']==0 and r['policy_step'] is None
                               and r['success'] and r['stats']['python_calls'] for r in batch)
                else:
                    assert all(r['sample_version']==self.step==r['policy_step'] and r['success'] is None
                               for r in batch)
                ids=[r['task_id'] for r in batch]
                count=sum(sum(x==1 if self.g=='A1' else x>0 for x in r['roles']) for r in batch)
                self.s.weight.value=self.step=self.step+1
                return dict(group=self.g,optimizer_step=self.step,policy_step=self.step-1,
                            ids=ids,batch=len(batch),loss=.1,grad_norm=.01,
                            loss_tokens=count,update_seconds=.01,peak_mib=[0],
                            teacher_scoring_tokens=count if self.g!='B1' else 0,
                            teacher_context_tokens=len(batch)*6 if self.g!='B1' else 0)

        def load(path,**kw):
            data=read(path)
            data['master']=[Parameter(n) for n in data['master']]
            return data

        def finish(d):
            for name in REPORTS:
                (d/name).write_text('SIMULATED\n', encoding='utf-8')

        fake=ModuleType('corpus')
        fake.__dict__.update(R=self.root,Corpus=Corpus,info=lambda *x:None,json=json,read=read,
                             append=self.append,events=events,save=save,digest=digest)
        engine=SimpleNamespace(Engine=Engine,seed_all=lambda:None,tokenizer=lambda:Model('tokenizer'),
                load_model=Model,peaks=lambda:{},weights_hash=lambda m:f'{m.kind}:{m.weight.value}',
                torch=SimpleNamespace(load=load,no_grad=contextlib.nullcontext,bfloat16='bf16'))
        metrics=module('metrics')
        metrics.DRAWS=32
        return dict(corpus=fake,engine=engine,closing=SimpleNamespace(finish=finish),metrics=metrics)

    def invoke(self,args,check):
        assert check and Path(args[2]).name=='formal.py' and args[-2] in ('train','eval')
        self.calls.append(tuple(args[-2:]))
        with patch.object(sys,'argv',args[2:]):
            module('formal').main()

    def launch(self,n):
        env={'OPD_RUN':f'p3_{n}','OPD_STOP':str(time.time()+7200),
             'OPD_RESUME':'' if n==1 else 'p3_1','CUDA_VISIBLE_DEVICES':''}
        with patch.dict(os.environ,env), patch.dict(sys.modules,self.mocks()), \
             patch.object(sys,'argv',['formal.py']), patch('subprocess.run',self.invoke):
            module('formal').main()

    def check(self):
        d=self.dir
        training=read(d/'training.json')
        summary=read(d/'summary.json')
        assert read(d.parent/'state.json')['phase']=='complete'
        assert summary['manifest_checked']
        for name in REPORTS+['P3_RESULTS.md']:
            assert (self.root/'reports'/name).is_file()
        for g in GROUPS:
            for split,ids in EVAL.items():
                rows=events(d/f'{g}_{split}.jsonl')
                assert [r['task_id'] for r in rows]==ids
                assert summary[split]['groups'][g]['assigned']==len(ids)
                assert all(r['sample_version']==(0 if g=='B0' else training[g]['steps']) for r in rows)
            if g=='B0':
                continue
            steps=events(d/(g+'_steps.jsonl'))
            rows=events(d/(g+('_demos.jsonl' if g=='B1' else '_rollouts.jsonl')))
            assert [r['task_id'] for r in rows]==TRAIN
            expected=[i for n,i in enumerate(TRAIN) if n not in ((5,7,9) if g=='B1' else (9,))]
            assert [i for step in steps for i in step['ids']]==expected
            assert [step['batch'] for step in steps]==[2]*(len(expected)//2)+[1]
            assert [step['global_step'] for step in steps]==list(range(1,len(steps)+1))
            assert training[g]['steps']==len(steps) and training[g]['exposures']==len(expected)
            assert training[g]['loss_tokens']==len(expected)*(2 if g=='A1' else 3)
            assert training[g]['teacher_before']==training[g]['teacher_after']=='9B:0'
            if g=='B1':
                assert [s['cursor'] for s in steps]==[5,5,10,12,12]
        assert sum(len(events(d/f'{g}_{k}.jsonl')) for g in GROUPS for k in EVAL)==28


class TestFormal(unittest.TestCase):
    def test_clean(self):
        with TemporaryDirectory(prefix='opd_sim_clean_') as tmp:
            sim=Sim(Path(tmp))
            sim.launch(1)
            sim.check()
            self.assertEqual(sim.calls,[('train',g) for g in GROUPS[1:]]+[('eval',g) for g in GROUPS])

    def test_rewind_pending_and_resume_evaluation(self):
        with TemporaryDirectory(prefix='opd_sim_resume_') as tmp:
            faults=[('B1_steps.jsonl',3),('A1_steps.jsonl',3),('A2_rollouts.jsonl',7),('B1_test.jsonl',2)]
            sim=Sim(Path(tmp),faults)
            for n,(name,_) in enumerate(faults,1):
                with self.assertRaisesRegex(Interrupted,name):
                    sim.launch(n)
            sim.launch(5)
            sim.check()
            self.assertEqual(sim.restores,[('B1',2,5,4),('A1',2,4,4),('A2',2,4,4)])
            self.assertEqual(len(events(sim.dir/'B1_demos.prior_p3_2.jsonl')),10)
            self.assertEqual(len(events(sim.dir/'A1_steps.prior_p3_3.jsonl')),3)
            self.assertEqual(len(events(sim.dir/'A2_rollouts.prior_p3_4.jsonl')),7)
            self.assertEqual([v['run'] for v in events(sim.dir/'B1_test.jsonl')],['p3_4']*2+['p3_5']*2)
            self.assertEqual(sim.calls.count(('eval','B0')),1)

    def test_invalid_completed_group(self):
        with TemporaryDirectory(prefix='opd_sim_eval_') as tmp:
            sim=Sim(Path(tmp),[('B1_test.jsonl',2)])
            with self.assertRaises(Interrupted):
                sim.launch(1)
            p=sim.dir/'B0_test.jsonl'
            data=events(p)
            data[0]['plan']='wrong'
            p.write_text(''.join(json.dumps(r)+'\n' for r in data))
            with self.assertRaises(AssertionError):
                sim.launch(2)

    def test_invalid_checkpoint_plan(self):
        with TemporaryDirectory(prefix='opd_sim_plan_') as tmp:
            sim=Sim(Path(tmp),[('B1_steps.jsonl',3)])
            with self.assertRaises(Interrupted):
                sim.launch(1)
            p=sim.root/'checkpoints/formal_p3_1/B1/state.pt'
            data=read(p)
            data['extra']['plan']='invalid'
            save(p,data)
            with self.assertRaises(AssertionError):
                sim.launch(2)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Do not disable Python assertions')
    unittest.main(verbosity=2)
