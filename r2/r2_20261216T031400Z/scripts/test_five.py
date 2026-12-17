"""Offline synthetic tests for the T0 supplement with the original R2 fixture."""
import hashlib
import json
import unittest
from unittest.mock import patch

import five as f
import r2analysis as a
import test_r2analysis as r


def rows(path):
    return list(map(json.loads,path.read_bytes().splitlines()))


def records(path,items):
    return r.write(path,"".join(map(a._dump,items)))


class TestFive(unittest.TestCase):
    def setUp(self):
        original = r.AnalysisTest("test_full_run")
        original.setUp()
        self.addCleanup(original.doCleanups)
        self.project,self.d,self.ids = original.p,original.d,original.ids
        self.old = original.old
        self.t = self.d/"t0"
        self.teacher = hashlib.sha256(b"teacher").hexdigest()
        parent = a.read(self.old/"plan.json")
        parent.update(teacher_hash=self.teacher)
        h1 = r.write(self.old/"plan.json",parent)
        self.enterContext(patch.object(a,"PARENT_SHA",h1))
        prior = a.read(self.old/"summary.json")
        old_path = self.old/"A2_test.jsonl"
        for split in a.SIZES:
            for g in a.GROUPS:
                path = self.old/f"{g}_{split}.jsonl"
                panel = rows(path)
                if path==old_path:
                    panel[3] = r.fixture("test3","A2",h1,original.weights["A2"],"cap")
                for row in panel:
                    row["plan"] = h1
                prior["input_sha256"][path.name] = records(path,panel)
        r.write(self.old/"summary.json",prior)
        p = dict(run=self.d.name,parent_plan=h1,trainable=1881825088,teacher_frozen=8953803264,
                 teacher_rev="original",deadline=1000,settings=dict(eval_ids=self.ids,teacher_hash=self.teacher))
        h = r.write(self.d/"plan.json",p)
        r.write(self.d/"plan.sha256",h+"\n")
        self.h = h
        lock = dict(n=704,plan=h,hashes=original.weights)
        r.write(self.d/"final_lock.json",lock)
        r.write(self.d/"manifests/candidates.json",original.candidates)
        progress = []
        for idx,g in enumerate(a.GROUPS):
            t0 = 50+idx*20
            progress.append(dict(group=g,phase="loading_eval",at=t0-1))
            for k,split in enumerate(a.SIZES):
                path = self.d/"eval"/f"{g}_{split}.jsonl"
                panel = rows(path)
                for j,row in enumerate(panel):
                    row.update(split=split,ordinal=j,plan=h,run=self.d.name)
                    progress.append(dict(group=g,phase="evaluate_"+split,at=t0+j+k*5,cursor=j,target=5))
                records(path,panel)
            progress.append(dict(group=g,phase="finished_eval",at=t0+10))
        records(self.d/"logs/progress.jsonl",progress)
        z = dict(inputs=self.ids,teacher_rev="original",teacher_parameters=p["teacher_frozen"],deadline=p["deadline"],
                 parent_plan=h,run=self.d.name,frozen=True,teacher_hash=self.teacher,
                 limits=dict(seed=42,sample=False,thinking=False,max_turns=10,max_calls=9,tool_chars=2000,whole_suffix=4096),
                 statistics=dict(seed=a.SEED,draws=a.DRAWS,paired=True))
        supplement = r.write(self.t/"plan.json",z)
        r.write(self.t/"plan.sha256",supplement+"\n")
        done = dict(test=5,dev=5,group="T0",plan=h,supplement=supplement,weight_hash=self.teacher,
                    checks=[dict(before=self.teacher,after=self.teacher)]*2,
                    probes=dict(active=[1,6]),input_sha256={})
        for k,split in enumerate(("test","dev")):
            panel = []
            for j,i in enumerate(self.ids[split]):
                mode = ["pass","pass","pass","miss","fault"][j]
                row = r.fixture(i,"T0",h,self.teacher,mode)
                begin = 48+k*10+j//2
                row.update(ordinal=j,split=split,run=self.d.name,begin_wall=begin,end_wall=begin+1,
                           replica=(1,6)[j%2],supplement=supplement)
                panel.append(row)
            path = self.t/"eval"/f"T0_{split}.jsonl"
            done["input_sha256"][path.name] = records(path,panel)
        r.write(self.t/"done.json",done)
        self.path = self.t/"eval/T0_test.jsonl"

    def run_analysis(self):
        return f.analyze(self.project,self.d)

    def test_complete_and_redacted(self):
        report = self.run_analysis()
        self.assertEqual(report["positions"],50)
        self.assertEqual(report["test"]["four"]["common_n"],4)
        panel = report["test"]["five"]
        self.assertEqual(panel["common_n"],3)
        self.assertEqual(report["test"]["new_exclusions"],["test4"])
        t = panel["groups"]["T0"]
        self.assertEqual((t["faults"],t["model_failures"]),(1,1))
        self.assertEqual(t["common"],a._count(2,3))
        self.assertEqual(t["valid"],a._count(3,4))
        self.assertEqual(t["conservative"],a._count(3,5))
        self.assertEqual(t["common_cost"]["generated_tokens"],12)
        self.assertEqual(t["common_behavior"]["mean_episode"],7)
        z = panel["pairs"]["A2-T0"]
        self.assertEqual((z["improved"],z["regressed"],z["both_success"],z["both_fail"]),(1,1,1,0))
        self.assertEqual(panel["distribution"]["A2"]["teacher_only"]["by_source"],{"srctest2":1})
        self.assertEqual(panel["distribution"]["A2"]["student_only"]["by_source"],{"srctest3":1})
        self.assertIsNone(panel["distillation"]["students"]["A2"]["gap_closure"])
        self.assertEqual(report["a2_exhaustion"]["paired"]["n"],3)
        self.assertEqual(report["a2_exhaustion"]["paired"]["new"],1)
        self.assertEqual(report["a2_exhaustion"]["paired"]["relieved"],1)
        self.assertEqual(report["throughput"]["overall"],f._window(48,120,50))
        self.assertEqual(report["throughput"]["groups"]["T0"]["wall_s"],13)
        self.assertEqual(report["throughput"]["replicas"]["1"]["n"],6)
        for name,digest in report["output_sha256"].items():
            path = self.d/name
            self.assertEqual(a.sha(path),digest)
            self.assertNotIn(r.SECRET,path.read_text(encoding="utf-8"))
        self.assertEqual(len(rows(self.t/"analysis/details.jsonl")),50)
        self.assertNotIn(r.SECRET,(self.t/"analysis/results.json").read_text(encoding="utf-8"))
        self.assertEqual(report["output_sha256"],self.run_analysis()["output_sha256"])

    def test_optional_dev_and_source_comparison(self):
        done = a.read(self.t/"done.json")
        done["dev"] = 0
        r.write(self.t/"done.json",done)
        r.write(self.t/"eval/T0_dev.jsonl","")
        base = self.run_analysis()
        self.assertEqual(base["positions"],45)
        self.assertNotIn("five",base["dev"])
        self.assertIn("four",base["dev"])
        # Build verified original R2 aggregate independently of five.py.
        groups = {}
        manifest = a.read(self.project/"manifests/data_manifest.json")["tasks"]
        weights = a.read(self.d/"final_lock.json")["hashes"]
        hashes = {}
        for split in a.SIZES:
            data = a._load_set(self.d/"eval",split,self.ids[split],manifest,self.h,hashes,current=weights)
            groups[split] = a.cohort(data)[0]
        r.write(self.d/"results.json",dict(plan_sha256=self.h,weights=weights,n=704,R2=groups,input_sha256=hashes))
        trained = {g:dict(cumulative=dict(candidates=704,exposures=628,steps=157,loss_tokens=314))
                   for g in ("B1","A1","A2")}
        r.write(self.d/"analysis/training.json",dict(plan=self.h,n=704,hashes=weights,groups=trained))
        self.assertEqual(self.run_analysis()["test"],base["test"])
        groups["test"]["common_n"] += 1
        r.write(self.d/"results.json",dict(plan_sha256=self.h,weights=weights,n=704,R2=groups,input_sha256=hashes))
        with self.assertRaisesRegex(ValueError,"comparison drift"):
            self.run_analysis()

    def test_reject_changed_inputs(self):
        original = rows(self.path)
        for field,value,expected in (("weight_hash","z","weight"),("replica",5,"replica"),
                                     ("task_id","test1","manifest"),("supplement","bad","supplement"),
                                     ("ordinal",1,"order"),
                                     ("end_wall",32,"clock"),("gold","tampered","digest"),
                                     ("input_ids",[10]+original[0]["input_ids"][1:],"prompt changed")):
            panel = [dict(original[0],**{field:value})]+original[1:]
            records(self.path,panel)
            with self.assertRaisesRegex(ValueError,expected):
                self.run_analysis()
        records(self.path,[original[0]]+original)
        with self.assertRaisesRegex(ValueError,"duplicate"):
            self.run_analysis()
        records(self.path,original[:-1])
        with self.assertRaisesRegex(ValueError,"completion count"):
            self.run_analysis()

    def test_negative_and_overshoot_gap(self):
        def gap(d,interval):
            contrasts = {"T0-B0":dict(delta_pp=d,net=d,ci95_pp=interval)}
            for g,x in zip(("B1","A1","A2"),(-2,4,7)):
                contrasts[g+"-B0"] = dict(net=x)
            return f._distill(dict(common_n=100,pairs=contrasts))
        for d,ci in ((0,[1,8]),(4,[1,8]),(5,[0,8]),(6,None),(-1,[-2,0])):
            z = gap(d,ci)
            self.assertFalse(z["report_gap_closure"])
            self.assertIsNone(z["students"]["A2"]["gap_closure"])
        z = gap(5,[.1,9])["students"]
        self.assertEqual(z["B1"]["gap_closure"],-.4)
        self.assertEqual(z["A1"]["gap_closure"],.8)
        self.assertEqual(z["A2"]["gap_closure"],1.4)
        self.assertEqual(z["A2"]["remaining_pp"],-2)


if __name__=="__main__":
    unittest.main(verbosity=2)
