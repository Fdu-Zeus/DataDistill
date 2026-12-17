"""Read-only R1 failure review. No task-table access or inference.

Run from R1's project root under the existing Linux launcher:
    python -B r2/<run_id>/scripts/r2infra.py

Only structural trace metadata and a whitelist of generic API names from
unreturned Python requests are retained. No text, answers or generated source
is copied into the audit. All executed cells are hard-coded probes below.
"""
import collections
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

sys.dont_write_bytecode = True
R = Path.cwd().resolve()
D = Path(__file__).resolve().parents[1]
R1 = R / "runs/p3/p3_1797356122"
PLAN = "ec61cc3b6e9a2251b6e4e65e023a72aef267b3a78f554798b705c7b8c36010ef"
GROUPS = ("B0", "B1", "A1", "A2")
SPLITS = ("dev", "test")
ENV = dict(PATH="/usr/bin:/bin", LC_ALL="C.UTF-8", OPENBLAS_NUM_THREADS="1",
           OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")


def require(cond, message):
    if not cond:
        raise RuntimeError(message)


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write(dst, text):
    require(dst.parent.resolve() in (D, D / "reports"), "destination must be in R2")
    dst.parent.mkdir(mode=0o700, parents=False, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=dst.parent, prefix=".infra_")
    with os.fdopen(fd, "w", encoding="utf8") as f:
        f.write(text.rstrip() + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, dst)


def integrity():
    require(D.parent == R / "r2", "wrong R2 script directory")
    p = R1 / "plan.json"
    require(sha(p) == sha(R / "configs/formal.json") == PLAN, "R1 plan mismatch")
    plan = read(p)
    require([plan[k] for k in ("n", "max_turns", "max_tokens", "max_python_calls",
                               "tool_output_chars")] == [64, 10, 4096, 9, 2000], "protocol mismatch")
    checks = {}
    for name in ("scripts/safeenv.py", "scripts/sandbox_tests.py", "scripts/grade_one.py",
                 "scripts/formal.py", "scripts/corpus.py", "scripts/episodes.py",
                 "scripts/metrics.py", "manifests/data_manifest.json", "manifests/grader.txt",
                 "manifests/runtime.txt", "manifests/dev_ids.json", "manifests/test_ids.json",
                 "upstream/envs/data_analysis_env/server/session.py",
                 "upstream/envs/data_analysis_env/server/grader.py",
                 "upstream/envs/data_analysis_env/server/sandbox.py",
                 "upstream/envs/data_analysis_env/server/tasks.py", "upstream/envs/data_analysis_env/answers.py"):
        checks[name] = sha(R / name)
        require(checks[name] == plan["hashes"][name], "R1 hash mismatch " + name)
    return plan, checks


# Only fixed operation names are recognized. A match is a diagnostic flag,
# not evidence that this particular operation ran or caused the failure.
_APIS = re.compile(r"\b(read_csv|read_json|read_table|open|print|head|tail|info|describe|"
                   r"to_string|to_markdown|groupby|sort_values|value_counts|crosstab|corr|corrcoef|"
                   r"cov|polyfit|dot|lstsq|pearsonr|mean|std|median|sum|idxmax|idxmin|pivot_table|"
                   r"to_numeric|astype|to_datetime|apply|merge|exit|quit|_exit|input|sleep)\s*\(")


def summarize_failure(rec):
    s = rec["stats"]
    attempts = [(turn["turn"], c) for turn in rec.get("trace", []) for c in turn["calls"]
                if c.get("name") == "run_python" and "seconds" in c]
    incomplete = [(t, c) for t, c in attempts if "rc" not in c]
    typ = s.get("error_type", "unspecified")
    if typ.startswith("grader_"):
        stage = "grader"
    elif not s["turns"]:
        stage = "bootstrap"
    elif incomplete:
        stage = "cell_no_result"
    else:
        stage = "session_other"
    step, call = incomplete[-1] if incomplete else (None, {})
    # Never evaluate, compile or echo this field. No model text or tool
    # output is sent to the execution harness.
    flags = sorted(set(_APIS.findall(call.get("argument") or "")))
    seconds = call.get("seconds")
    if s["timeout"]:
        evidence = ("wall_limit_consistent" if seconds is not None and seconds >= 29.8
                    else "cpu_limit_consistent" if (s.get("cpu_seconds") or 0) >= 59.9
                    else "timeout_not_localized")
    elif stage == "cell_no_result":
        evidence = "no_rc_worker_or_protocol"
    else:
        evidence = "exception_class_only"
    return dict(error=typ, timeout=s["timeout"], stage=stage, evidence=evidence,
                turn=step, turns=s["turns"], cell_seconds=seconds, api_markers=flags,
                cpu_seconds=s.get("cpu_seconds"), startup_seconds=s.get("startup_seconds"),
                attempted=s["python_calls"], returned_rc0=sum(c.get("rc") == 0 for _, c in attempts),
                returned_rc1=sum(c.get("rc") == 1 for _, c in attempts))


def audit_traces(plan):
    summary = read(R1 / "summary.json")
    paired = read(R1 / "paired.json")
    groups = {}
    hashes = {}
    affected = {}
    for split in ("test", "dev", "train"):
        groups[split], affected[split] = {}, {}
        for g in GROUPS if split != "train" else GROUPS[1:]:
            if split == "train":
                fname = g + ("_demos.jsonl" if g == "B1" else "_rollouts.jsonl")
                reference = read(R1 / (g + "_done.json"))["episodes_sha"]
                ids = plan["ids"]
            else:
                fname = g + "_" + split + ".jsonl"
                reference = summary["input_sha256"][fname]
                ids = plan["eval_ids"][split]
            path = R1 / fname
            hashes[fname] = sha(path)
            require(hashes[fname] == reference, fname + " digest mismatch")
            errors = collections.Counter()
            seen, valid, turn_limit, token_limit, python_rc1 = [], 0, 0, 0, 0
            with path.open("rb") as f:
                for line in f:
                    rec = json.loads(line)
                    tid = rec["task_id"]
                    seen.append(tid)
                    require(rec["plan"] == PLAN and rec["group"] == g, fname + " wrong attribution")
                    s = rec["stats"]
                    if s["env_failure"]:
                        x = summarize_failure(rec)
                        affected[split].setdefault(tid, {})[g] = x
                        errors[x["error"]] += 1
                    else:
                        valid += 1
                        turn_limit += int(s["turn_limit"])
                        token_limit += int(s["token_limit"])
                        python_rc1 += s["python_errors"]
            require(seen == ids and len(set(ids)) == len(ids), fname + " task mismatch")
            groups[split][g] = dict(n=len(ids), valid=valid, turn_limit=turn_limit,
                                    token_limit=token_limit, python_errors_valid=python_rc1, errors=dict(errors))
        if split in SPLITS:
            by_id = {i: list(v) for i, v in affected[split].items()}
            require(by_id == paired[split]["environment_failures"], split + " paired mismatch")
    return dict(input_hashes=hashes, groups=groups, failures=affected)


def synthetic_grader():
    results = []
    for candidate, expected in (("12.0005", True), ("317", False)):
        payload = dict(gold="12", candidate=candidate, atol=.001, rtol=0., reward_mode="numeric")
        with tempfile.TemporaryDirectory(prefix="opd_r2_grader_", dir="/tmp") as d:
            os.chmod(d, 0o555)
            proc = subprocess.run([str(R / ".grader/bin/python"), "-IB", str(R / "scripts/grade_one.py")],
                                  input=json.dumps(payload), text=True, env=ENV, cwd=d, timeout=20,
                                  capture_output=True, close_fds=True)
        require(proc.returncode == 0, "synthetic grader failed")
        result = json.loads(proc.stdout)
        require(result["success"] is expected, "synthetic numeric grade mismatch")
        results.append(result["grade_method"])
    return results


def smoke():
    # The pinned tests only create their own synthetic objects in /tmp.
    require(sha(D / "scripts/sandbox_tests.py") == sha(R / "scripts/sandbox_tests.py"), "test runner mismatch")
    p = subprocess.run(["/opt/conda/bin/python", "-B", str(D / "scripts/sandbox_tests.py")],
                       env=ENV, cwd="/", capture_output=True, timeout=90, close_fds=True)
    require(p.returncode == 0, "R1 pinned isolation tests failed")
    result = json.loads(p.stdout)
    for k in ("ok", "uid_separation", "file_guards", "limits_checked", "persistent_recovery",
              "socket_fork_exec_ipc_writes_denied", "cleanup", "crash", "timeout", "reset"):
        require(result[k] is True, "isolation check failed " + k)
    return result


# All tasks use the same file verification cell. It never emits data values or filenames.
VERIFY = """import os, hashlib
assert os.getuid()!=0 and not os.environ and not os.access('/input',os.W_OK)
assert os.getcwd()=='/input' and os.listdir('/')==['input']
assert not os.path.exists('/proc') and not os.path.exists('/dev')
assert all(not os.access(x,os.W_OK) for x in os.listdir('.'))
print(' '.join(sorted(hashlib.sha256(open(n,'rb').read()).hexdigest() for n in os.listdir('.'))))
"""
FRAME = """import pandas as pd, numpy as np
df=pd.DataFrame({'a':[1.,2.,3.,4.], 'b':[1.,2.,3.,4.], 'k':['b','a','b','a']})
"""
PROBES = {
    "np_corrcoef": """for n in (16, 1024, 32768):
    a=np.arange(n,dtype=float)
    assert abs(np.corrcoef(a,2*a)[0,1]-1) < 1e-6""",
    "series_corr": """for n in (16, 1024, 32768):
    a=pd.Series(np.arange(n,dtype=float))
    assert abs(a.corr(2*a)-1) < 1e-6
    a.iloc[0]=np.nan
    assert abs(a.corr(3*a)-1) < 1e-6""",
    "frame_corr": """for n in (16, 1024, 32768):
    a=np.arange(n,dtype=float)
    tab=pd.DataFrame({'x':a, 'y':a*2, 'z':a*3})
    tab.loc[1, 'x']=np.nan
    print(tab.corr())
    assert abs(tab.corr().iloc[0,1]-1)<1e-6""",
    "frame": """assert df.groupby('k')['a'].sum().loc['a']==6.0
assert df.describe().shape==(8,2)
assert df.sort_values('a').head(1).shape==(1,3)""",
    "crosstab": "assert pd.crosstab(df.k,df.a).shape==(2,4)",
    "numeric": """assert abs(np.dot(df.a,df.b)-30)<1e-6
assert abs(np.polyfit(df.a,df.b,1)[0]-1)<1e-6""",
    "format": """import io
df.info(buf=io.StringIO())
assert df.to_string() and df.value_counts().sum()==4
assert pd.to_numeric(pd.Series(['1','2'])).sum()==3""",
}


def verify_files(safe, failures):
    manifest = read(R / "manifests/data_manifest.json")["tasks"]
    inputs, touched = {}, {}
    for split in ("test", "dev", "train"):
        for tid in sorted(failures[split]):
            item = manifest[tid]
            require(item["split"] == split, "task split mismatch")
            fs = item["files"]
            sizes = []
            for h in fs.values():
                require(re.fullmatch("[a-f0-9]{64}", h), "invalid file object")
                path = R / "files" / h
                if h not in touched:
                    require(path.is_file() and not path.is_symlink() and sha(path) == h,
                            "unavailable or corrupted input " + h)
                    touched[h] = path.stat().st_size
                sizes.append(touched[h])
            inputs[tid] = dict(split=split, hashes=sorted(fs.values()), bytes=sum(sizes),
                               host_ok=True, in_jail=None)
            if split == "train":
                continue
            with safe.Sandbox({n:R / "files" / h for n,h in fs.items()}) as s:
                stdout, _, rc = s.run(VERIFY)
                require(rc == 0 and stdout.strip().split() == sorted(fs.values()),
                        "in-jail file verification failed " + tid)
            inputs[tid].update(in_jail=True, cpu_seconds=s.cpu_seconds, maxrss_kib=s.peak_rss_kib)
    return inputs


def synthetic(safe):
    # Use separate clean sessions for each test. A worker exit is observable
    # without disclosing an environment exception to any real model.
    result = {}
    with tempfile.TemporaryDirectory(prefix="opd_r2_synthetic_", dir="/tmp") as d:
        safe._FILES = Path(d)
        contents = b"x\n1\n2\n"
        src = Path(d) / hashlib.sha256(contents).hexdigest()
        src.write_bytes(contents)
        for name, code in PROBES.items():
            q, proc = {}, None
            try:
                with safe.Sandbox({"data.csv": src}) as s:
                    proc = s.proc
                    out, err, rc = s.run(FRAME + code + "\nprint('OK')")
                    q.update(ok=rc == 0 and out.strip().endswith("OK"), rc=rc, error=err[-300:])
            except (RuntimeError, OSError) as exc:
                q.update(ok=False, error=type(exc).__name__, reason=str(exc.__cause__)[:150],
                         exit_status=proc.returncode if proc else None)
            result[name] = q
    return result


def build_report(data):
    errors = data["failures"]
    counts = data["groups"]
    rows = ["# R2 启动前核查 R1 环境故障", "",
            "父运行为 " + R1.name + "，计划 SHA-256 为 " + PLAN + "。复核了原计划、必要脚本、输入清单和 11 份逐题记录的摘要、所属组和 ID 顺序。"
            "评测故障图与 paired.json 一致。仅分析调用元数据和未返回调用的通用 API 名称，未访问题表、参考答案或模型分数，未执行历史生成代码，未运行模型。", "",
            "## 首次执行及分母", "",
            "| 集合 | 组 | 分派 | 环境有效 | RuntimeError | 超时异常 | 有效题轮次耗尽 | 有效题 token 耗尽 |",
            "|---|---|---:|---:|---:|---:|---:|---:|"]
    for split, by_group in counts.items():
        for g, a in by_group.items():
            rows.append(f"| {split} | {g} | {a['n']} | {a['valid']} | "
                        f"{a['errors'].get('RuntimeError',0)} | {a['errors'].get('TimeoutError',0)} | "
                        f"{a['turn_limit']} | {a['token_limit']} |")
    a = counts["test"]["A2"]
    rows.extend(["", f"测试四组共同排除 {len(errors['test'])} 题，涉及 {sum(map(len, errors['test'].values()))} 个组题位置。"
                 f"共同有效 {a['n']-len(errors['test'])} 题。A2 的轮次耗尽率为 {a['turn_limit']}/{a['valid']} = "
                 f"{a['turn_limit']/a['valid']:.1%}，分母为 A2 自身环境有效题。轮次和 token 按原程序的终止原因互斥计数。"
                 "训练中的环境有效仅表示环境路径可用，B1 另须满足成功执行与判分条件。", "",
                 "## 排除题复查", "",
                 "| 集合 | 任务 ID | 文件数 / 字节 | 受影响组 | 已完成 Python 调用 / 尝试 | 无返回轮次 |",
                 "|---|---|---:|---|---|---|"])
    for split in ("test", "dev"):
        for tid, details in sorted(errors[split].items()):
            inp = data["files"][tid]
            groups = "、".join(g + (" 超时" if x["timeout"] else "") for g,x in details.items())
            calls = "、".join(f"{g} {x['returned_rc0']+x['returned_rc1']}/{x['attempted']}" for g,x in details.items())
            turns = "、".join(f"{g} {x['turn'] or x['stage']}" for g,x in details.items())
            rows.append(f"| {split} | {tid} | {len(inp['hashes'])} / {inp['bytes']:,} | {groups} | {calls} | {turns} |")
    bucket = collections.Counter(x["stage"] for v in errors["test"].values() for x in v.values())
    rows.extend(["", "所有列出的评测输入均在主机和各自的只读沙盒中逐文件复算 SHA-256，名称映射由冻结清单提供。"
                 "训练故障题只在主机核对字节。当前可达性无法追溯证明历史时刻的挂载状态。"
                 f"测试中有 {bucket['cell_no_result']} 次工具请求已计时但缺少 rc，"
                 f"{bucket['bootstrap']} 次在首轮生成前失败，{bucket['grader']} 次有评分器异常标记，"
                 f"{bucket['session_other']} 次位于其余会话边界。", "",
                 "R1 的 Sandbox.run 把子进程提前退出、协议帧异常等合并为 RuntimeError。"
                 "上层只保留异常类、调用耗时和 CPU 时间，未保存底层信号、进程退出码或当时的内存峰值。"
                 "TimeoutError 可能来自 30 秒调用时限或 60 秒进程 CPU 上限。缺少返回码不等于普通模型代码报错，"
                 "也不能据此断言内存溢出、依赖缺失或基础设施故障已证实。逐条证据保存在 infra.json 的 failures 中。", "",
                 "## 现时隔离、资源和依赖", ""])
    smoke = data["isolation"]
    hits = sum("corr" in x["api_markers"] for v in errors["test"].values() for x in v.values()
               if x["error"] == "RuntimeError")
    total = sum(x["error"] == "RuntimeError" for v in errors["test"].values() for x in v.values())
    rows.extend([f"测试集中 {total} 次 RuntimeError 里，{hits} 次未返回的调用文本含 corr 调用标记。"
                 "这是静态关联，无法证明实际崩溃发生在该函数。没有重放生成代码。"
                 "在原沙盒和 R2 沙盒中，分别使用独立的合成会话测试 NumPy corrcoef、pandas Series.corr 和 DataFrame.corr，"
                 "各覆盖 16、1,024、32,768 行，并在 pandas 用例中加入缺失值。每项独立启动，避免一个异常遮蔽其余结果。", "",
                 "| 合成操作 | R1 | R2 |", "|---|---|---|"])
    def status(q):
        if q["ok"]:
            return "通过"
        if "rc" in q:
            return "Python 异常 rc=" + str(q["rc"])
        return q.get("error", "异常") + "，退出状态 " + str(q.get("exit_status"))
    for k,v in data["synthetic"].items():
        rows.append(f"| {k} | {status(data['r1_synthetic'][k])} | {status(v)} |")
    rows.extend(["", "R2 在可信启动阶段用固定合成表格预载 pandas 延迟导入模块及 NumPy 线性代数操作，"
                 "不在执行期间扩大导入范围。保留 R1 权限、文件边界、资源上限和过滤器。"
                 "新增仅面向监督日志的故障类别、退出状态、CPU 和 RSS 记录。清理也会发送 SIGKILL，不能凭退出状态 −9 推断 OOM。"
                 "即使合成探针通过，也不将 R1 故障重分类或补分。", ""])
    rows += [f"固定合成测试通过。NumPy {smoke['numpy']}、pandas {smoke['pandas']}，"
             f"{smoke['sessions']} 个会话，最多 {smoke['concurrent_workers']} 个同时存活。"
             f"单进程峰值 RSS 最大 {smoke['max_process_rss_kib']:,} KiB，测试用时 {smoke['wall_seconds']:.2f} 秒。"
             "测试验证 UID 隔离、只读输入、系统调用限制、禁网、进程创建拒绝、错误恢复、超时、清理和资源上限。"
             "每进程地址空间 4 GiB，单进程，32 个文件描述符，写文件上限 0。"
             "固定数值样例还检查了独立判分器的正确与错误分支。", "",
             "合成表格探针覆盖聚合、描述统计、相关性、数值计算和格式化。"
             "其中通过项为 " + "、".join(n for n,x in data["synthetic"].items() if x["ok"]) + "。"
             "未通过项为 " + ("、".join(n for n,x in data["synthetic"].items() if not x["ok"]) or "无") + "。"
             "这些操作只使用合成数据。小规模探针不能证明所有执行路径都稳定。", "",
             "## R2 统一故障口径", "",
             "1. 首次执行单独保留。沿用 R1 的逐题单次评测，不因错误答案、代码异常、格式错误、调用次数或长度用尽择优重试。"
             "普通 Python 异常返回 rc=1，作为可见观察，保留在原分母内。",
             "2. 会话无法启动、工作进程未返回、执行超时、判分器故障分别记录。"
             "这些记录按 R1 环境有效性标记报告，证据不足时不认定为可重试的基础设施问题。"
             "只有独立确认的基础设施故障可做一次同配置敏感性复跑，不覆盖首跑。发现隔离失效应停用该路径。",
             "3. 当前 5 道测试排除题只用于核查，不作为 R2 排除名单。R2 重新按每组实际状态计算共同有效集，"
             "同时保留全 85 题保守统计。两轮比较只在八组均有效的同题交集进行。", ""]
    return "\n".join(rows)


def main():
    os.umask(0o077)
    start = time.monotonic()
    plan, checked = integrity()
    data = audit_traces(plan)
    data.update(parent=R1.name, plan_sha256=PLAN, scripts_and_manifests=checked,
                audit_sha256=sha(Path(__file__)), time_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    print("R1 trace counts", json.dumps(data["groups"]), flush=True)
    def isolation(root, name):
        spec = importlib.util.spec_from_file_location(name, root / "scripts/safeenv.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        require(mod.ROOT == R, "wrong sandbox data root")
        return mod
    safe = isolation(D, "_r2_isolation")
    data["r2_sandbox_sha256"] = sha(D / "scripts/safeenv.py")
    data["r1_synthetic"] = synthetic(isolation(R, "_r1_isolation"))
    print("R1 synthetic", data["r1_synthetic"], flush=True)
    data["isolation"] = smoke()
    data["grader"] = synthetic_grader()
    data["files"] = verify_files(safe, data["failures"])
    data["synthetic"] = synthetic(safe)
    data["elapsed_s"] = time.monotonic() - start
    data["ok"] = all(x["ok"] for x in data["synthetic"].values())
    write(D / "infra.json", json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False))
    write(D / "reports/INFRA_AUDIT.md", build_report(data))
    print("synthetic", data["synthetic"], flush=True)
    print("infra status", data["ok"], "seconds", round(data["elapsed_s"],2), flush=True)
    require(data["ok"], "investigate failed synthetic operation before rollout")


if __name__ == "__main__":
    main()
