"""Small offline fixture for R2 post-processing. Run with python -B test_r2analysis.py."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import r2analysis as a


SECRET = "SENSITIVE-EVAL-TEXT"


def write(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    data = obj if isinstance(obj, str) else a._dump(obj)
    path.write_bytes(data.encode())
    return a.sha(path)


def fixture(task, g, plan, weight, mode):
    fault, capped, correct = mode=="fault", mode=="cap", mode in ("pass","repair")
    reason = dict(fault="env_failure",cap="turn_limit",invalid="invalid",miss="submit_answer",
                  repair="submit_answer",**{"pass":"submit_answer"})[mode]
    turns = 0 if fault else 10 if capped else 1 if mode=="invalid" else 3 if mode=="repair" else 2
    ids, roles, trace = [1,1], [0,0], []
    calls = failures = generated = observed = prefill = 0
    submitted = reason=="submit_answer"
    for t in range(1,turns+1):
        start = len(ids)
        prefill += start
        roles.extend([t,t])
        ids.extend([2,248046])
        generated += 2
        event = dict(turn=t,start=start,end=len(ids),eos=248046,calls=[],text=SECRET)
        if t < turns:
            error = (mode=="repair" and t==1) or (capped and t in (2,3))
            calls += 1
            failures += int(error)
            event["calls"].append(dict(name="run_python",argument=SECRET,rc=int(error),
                                      output="KeyError: "+SECRET if error else SECRET))
            observed += 1
            ids.append(1)
            roles.append(0)
            event["context_end"] = len(ids)
        elif submitted:
            event["calls"].append(dict(name="submit_answer",argument=SECRET,output=SECRET))
        elif capped:
            event["calls"].append(dict(name="run_python",argument=SECRET,invalid=True))
        trace.append(event)
    s = dict(env_failure=fault,timeout=fault,error_type="grader_timeout" if fault else "",
             sample=False,seed=42,turns=turns,stop_reason=reason,turn_limit=capped,token_limit=False,
             python_calls=calls,python_errors=failures,tool_calls=calls+int(submitted or capped),
             submitted=submitted,answered=submitted,invalid_output=not fault and not submitted,
             invalid_tool_calls=int(capped),input_tokens=prefill,generated_tokens=generated,
             observation_tokens=observed,prompt_tokens=2,total_tokens=prefill+generated,
             recovery_eligible=bool(failures),corrected=mode=="repair" or capped,wall_seconds=1.,
             generation_seconds=.5,tool_seconds=.1,cpu_seconds=None if fault else .1)
    return dict(stats=s,source="src"+task,cluster="cl"+task,group=g,plan=plan,weight_hash=weight,
                task_id=task,input_ids=ids,roles=roles,trace=trace,success=correct,
                answer=(SECRET if correct else "INCORRECT-"+SECRET) if submitted else None,
                grade_method="environment_failure" if fault else "exact" if correct else
                "invalid" if not submitted else "miss",gold=SECRET)


class AnalysisTest(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.p = Path(self.temp.name)
        d = self.d = self.p/"r2"/"synthetic"
        old = self.old = self.p/"runs/p3"/a.PARENT
        self.weights = {g:hashlib.sha256(g.encode()).hexdigest() for g in a.GROUPS}
        self.ids = {split:[split+str(j) for j in range(5)] for split in ("dev","test")}
        diag = ["diag"+str(n) for n in range(16)]
        self.candidates = ["train"+str(n) for n in range(64)]
        manifest = {i:dict(source="src"+i,cluster="cl"+i,split=split)
                    for split,ids in {**self.ids,"train":diag+self.candidates}.items() for i in ids}
        m = "manifests/data_manifest.json"
        manifest_sha = write(self.p/m,dict(tasks=manifest))
        h1 = write(old/"plan.json",dict(hashes={m:manifest_sha},eval_ids=self.ids,
                   student_hash=self.weights["B0"],ids=self.candidates,smoke_excluded=[]))
        self.enterContext(patch.multiple(a,PARENT_SHA=h1,SIZES={"dev":5,"test":5},DRAWS=40))
        h2 = self.h2 = write(d/"plan.json",dict(parent_plan=h1,run=d.name))
        write(d/"final_lock.json",dict(plan=h2,n=64,hashes=self.weights))
        write(d/"manifests/candidates.json",self.candidates)
        write(d/"manifests/diagnostic.json",diag)
        write(d/"diag_lock.json",dict(n=16))
        original = {"input_sha256":{}}
        for split,ids in self.ids.items():
            # Fault in R1 on task 0, R2 on task 1. R2 common includes task 0.
            old_modes = dict(B0=["fault","pass","pass","miss","invalid"],
                             B1=["pass","miss","pass","miss","miss"],
                             A1=["pass","pass","pass","miss","miss"],
                             A2=["miss","pass","pass","miss","pass"])
            new_modes = dict(B0=["pass","pass","pass","miss","invalid"],
                             B1=["pass","fault","pass","miss","miss"],
                             A1=["pass","pass","miss","miss","pass"],
                             A2=["pass","miss","cap","repair","pass"])
            summary = original[split] = dict(common_valid=4,groups={},paired={})
            for g in a.GROUPS:
                name = f"{g}_{split}.jsonl"
                for modes,root,plan in ((old_modes,old,h1),(new_modes,d/"eval",h2)):
                    rows = [fixture(i,g,plan,self.weights[g],mode) for i,mode in zip(ids,modes[g])]
                    digest = write(root/name,"".join(map(a._dump,rows)))
                    if root==old:
                        original["input_sha256"][name] = digest
                        summary["groups"][g] = dict(
                            common=dict(tasks=4,successes=modes[g][1:].count("pass")),
                            valid=dict(tasks=5-modes[g].count("fault"),successes=modes[g].count("pass")))
        write(old/"summary.json",original)
        for g in a.GROUPS:
            write(d/"eval"/(g+"_diagnostic.jsonl"),"".join(
                a._dump(fixture(i,g,h2,self.weights[g],"pass")) for i in diag))

    def replay(self,task="test1",mode="pass",times=1):
        row = fixture(task,"B1",self.h2,self.weights["B1"],mode)
        write(self.d/"eval/B1_test_replay.jsonl",a._dump(row)*times)

    def test_full_run(self):
        self.replay()
        self.assertEqual(a.analyze(self.p,self.d),a.read(self.d/"results.json"))
        summary = a.read(self.d/"results.json")
        self.assertEqual(summary["R2"]["diagnostic"]["common_n"],16)
        panel = summary["R2"]["test"]
        self.assertEqual(panel["common_n"],4)
        self.assertEqual(panel["groups"]["B1"]["valid"],a._count(2,4))
        self.assertEqual(panel["groups"]["B1"]["conservative"],a._count(2,5))
        self.assertEqual(panel["groups"]["A2"]["common"],a._count(3,4))
        self.assertEqual(summary["sensitivity"]["test"]["common_n"],5)
        self.assertEqual(summary["sensitivity"]["test"]["groups"]["B1"]["common"],a._count(3,5))
        cross = summary["cross_round"]["test"]
        self.assertEqual(cross["common_n"],3)
        self.assertEqual(set(cross["exclusions"]),{"test0","test1"})
        p = cross["pairs"]["R2_A2-R1_A2"]
        self.assertEqual((p["improved"],p["regressed"],p["unchanged"],p["delta_pp"]),(1,1,1,0.))
        self.assertEqual(len(p["ci95_pp"]),2)
        x = panel["groups"]["A2"]["exhausted"]
        self.assertEqual((x["repeat_code_calls"],x["repeat_error_calls"],x["frequent_short"]),(8,1,1))
        self.assertEqual((x["continued_calls"],x["continued"],x["no_submit"]),(8,1,1))
        self.assertEqual(panel["groups"]["A2"]["behavior"]["recovered"],1)
        self.assertEqual(panel["groups"]["B0"]["behavior"]["invalid"],1)
        details = [json.loads(line) for line in (self.d/"eval_details.jsonl").read_bytes().splitlines()]
        self.assertEqual(len(details),2*2*4*5+16*4+1)
        self.assertTrue(any(r["matched_peer"] and not r["matched_self"] for r in details))
        self.assertIn("test2",next(v["task_id"] for v in summary["case_selection"] if v["n"]))
        for name in list(summary["output_sha256"])+["results.json"]:
            self.assertNotIn(SECRET,(self.d/name).read_text(encoding="utf-8"))
        self.assertEqual(summary["output_sha256"],a.analyze(self.p,self.d)["output_sha256"])

    def test_partial_diag_and_failed_replay(self):
        write(self.d/"eval/A2_diagnostic.jsonl","")
        self.replay(mode="fault")
        summary = a.analyze(self.p,self.d)
        self.assertNotIn("diagnostic",summary["R2"])
        self.assertEqual(summary["sensitivity"]["test"]["common_n"],4)
        write(self.d/"diag_lock.json",dict(n=0))
        self.assertNotIn("diagnostic",a.analyze(self.p,self.d)["R2"])

    def test_reject_replaying_valid_and_duplicate(self):
        for opts in (dict(task="test2"),dict(times=2)):
            self.replay(**opts)
            with self.assertRaisesRegex(ValueError,"duplicate or unexpected"):
                a.analyze(self.p,self.d)

    def test_reject_tamper(self):
        for path,part,repl,error in (
            (self.old/"B0_dev.jsonl",SECRET,"CHANGED","R1 input digest"),
            (self.d/"eval/B1_test.jsonl",self.weights["B1"],self.weights["A2"],"weight mismatch"),
            (self.d/"eval/B0_dev.jsonl","248046","250000","EOS mismatch")):
            before = path.read_bytes()
            write(path,before.decode().replace(part,repl))
            with self.assertRaisesRegex(ValueError,error):
                a.analyze(self.p,self.d)
            path.write_bytes(before)

    def test_parallel_and_unseen_results(self):
        row = fixture("x","A2",self.h2,self.weights["A2"],"pass")
        calls = row["trace"][0]["calls"]
        calls[:0] = [dict(calls[0],rc=1)]*2
        row["trace"][0].pop("context_end")
        trace, outputs, corrected = a._execution_detail(row)
        self.assertEqual(outputs,{})
        self.assertFalse(corrected)
        self.assertEqual(trace[0]["errors"],2)
        self.assertFalse(any(c["repeated_error"] or c["repeated_code"] for c in trace[0]["calls"]))

    def test_unequal_cluster_sizes(self):
        data = {g:{str(j):dict(success=g=="A2" and j<4,cluster=int(j>=4)) for j in range(5)}
                for g in a.GROUPS}
        contrasts = a._paired(data,data["A2"],a.PAIRS)[0]
        self.assertEqual(contrasts["A2-B0"]["delta_pp"],80)
        self.assertEqual(contrasts["A2-B0"]["ci95_pp"],[0,100])
        self.assertEqual(contrasts["A2-B0"],contrasts["A2-B1"])
        one = a._paired(data,["0","1"],a.PAIRS)[0]
        self.assertIsNone(one["A2-B0"]["ci95_pp"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
