"""Build four local P4 reports from one validated P3 run. No model/code execution."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean

GROUPS = ("B0", "B1", "A1", "A2")
TRAIN = GROUPS[1:]
SPLITS = ("dev", "test")


def require(ok, what):
    if not ok:
        raise ValueError(f"P4 evidence check failed: {what}")


def _bad(token):
    raise ValueError(f"Non-finite JSON value: {token}")


def read(path):
    return json.loads(path.read_bytes(), parse_constant=_bad)


def records(path):
    with path.open("rb") as f:
        for line in f:
            yield json.loads(line, parse_constant=_bad)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def pct(x):
    return "无分母" if x is None else f"{x:.1%}"


def pp(x):
    return "无法比较" if x is None else f"{100*x:+.2f}"


def score(row):
    return f'{row["successes"]}/{row["tasks"]}（{pct(row["success_rate"])}）'


def ids(items):
    return "、".join(f"`{i}`" for i in sorted(items)) or "无"


def _check_plan(project, p, manifest):
    require(p["fits"] is True and p["seed"] == 42 and tuple(p["groups"]) == GROUPS, "formal plan")
    require((p["student"], p["teacher"]) == ("Qwen/Qwen3.5-2B", "Qwen/Qwen3.5-9B"), "models")
    require(p["micro_batch"] == 1 and p["accumulation"] == 2 and p["lr"] > 0, "batch or LR")
    require(p["hashes"], "missing frozen digests")
    for name, ref in p["hashes"].items():
        path = Path(name)
        require(not path.is_absolute() and ".." not in path.parts and sha(project / path) == ref,
                f"frozen file changed: {name}")
    splits = {}
    for split in ("train", *SPLITS):
        items = read(project / "manifests" / f"{split}_ids.json")
        require(items and len(items) == len(set(items)) and
                all(re.fullmatch(r"[A-Za-z0-9_.-]+", i) for i in items), f"{split} ID list")
        if split != "train":
            require(items == p["eval_ids"][split], f"{split} frozen evaluation IDs")
        rows = [manifest["tasks"][i] for i in items]
        require(all(m["split"] == split and m["files"] for m in rows), f"{split} manifest")
        keys = {"id": set(items), "source": {m["source"] for m in rows},
                "cluster": {m["cluster"] for m in rows},
                "file": {h for m in rows for h in m["files"].values()}}
        for name, prev in splits.items():
            for k in keys:
                require(keys[k].isdisjoint(prev[k]), f"{name}/{split} overlap: {k}")
        splits[split] = keys
    require(len(p["ids"]) == len(set(p["ids"])) == p["n"] > 0 and
            set(p["ids"]) <= splits["train"]["id"] - set(p["smoke_excluded"]), "training IDs")
    require(p["eval_count"] == 4 * sum(len(p["eval_ids"][k]) for k in SPLITS), "evaluation count")
    return len(splits["train"]["id"])


def _check_masks(rec, p):
    roles, tokens, trace = rec["roles"], rec["input_ids"], rec["trace"]
    s = rec["stats"]
    first = s["prompt_tokens"]
    expected = [0] * len(tokens)
    require(0 < first <= len(tokens) <= first + p["max_tokens"], "length cap")
    require(len(trace) == s["turns"] <= p["max_turns"], "turn count")
    cursor = first
    for n, ev in enumerate(trace, 1):
        lo, hi = ev["start"], ev["end"]
        require(cursor == lo < hi <= len(tokens) and n == ev["turn"], "turn boundaries")
        expected[lo:hi] = [n] * (hi - lo)
        if ev["eos"] is not None:
            require(tokens[hi-1] == ev["eos"] in (248044, 248046), "EOS ID")
        cursor = ev.get("context_end", hi)
        require(hi <= cursor <= len(tokens), "observation boundaries")
    require(cursor == len(tokens) and roles == expected and roles.count(1) == s["first_turn_tokens"]
            and len(tokens) - roles.count(0) == s["generated_tokens"]
            and roles.count(0) - first == s["observation_tokens"], "token provenance")
    require(s["python_calls"] <= 9, "tool cap")


def _check_training(root, project, p, training, manifest):
    audit = {}
    ref = sha(root / "plan.json")
    for g in TRAIN:
        t = training[g]
        require(t["plan"] == ref and t == read(root / f"{g}_done.json"), f"{g} plan or summary")
        require(t["student_before"] == p["student_hash"] != t["student_after"]
                and t["teacher_before"] == t["teacher_after"] == p["teacher_hash"], f"{g} model hashes")
        for key in ("student_before", "student_after", "teacher_before", "teacher_after"):
            require(re.fullmatch("[0-9a-f]{64}", t[key]), f"{g} {key}")
        for key in ("candidates", "exposures", "student_generated_tokens", "teacher_generated_tokens",
                    "teacher_scoring_tokens", "loss_tokens", "steps", "env_failures"):
            require(type(t[key]) is int and t[key] >= 0, f"{g} {key}")
        require(t["candidates"] == p["n"] and t["wall_s"] > 0 and t["gpu_hours_upper"] > 0,
                f"{g} count or costs")
        path = root / (f"{g}_rollouts.jsonl" if g != "B1" else "B1_demos.jsonl")
        used, logs, cpu, cpu_n, faults = [], {}, 0., 0, 0
        for k, rec in enumerate(records(path)):
            i, s = rec["task_id"], rec["stats"]
            require(k < p["n"] and i == p["ids"][k] and rec["index"] == k, f"{g} candidate {k}")
            require(rec["cluster"] == manifest["tasks"][i]["cluster"] and s["sample"] == (g != "B1"),
                    f"{g} source or sampling")
            require(rec["group"] == g and rec["plan"] == ref and s["seed"] == 42+k, f"{g} seed/plan")
            _check_masks(rec, p)
            if s["cpu_seconds"] is not None:
                cpu += s["cpu_seconds"]
                cpu_n += 1
            faults += int(s["env_failure"])
            if not s["env_failure"] and (g != "B1" or (rec["success"] is True and s["python_calls"] > s["python_errors"])):
                used.append(i)
            logs[i] = (rec.get("policy_step"), s["first_turn_tokens"], s["generated_tokens"], len(rec["roles"]))
        require(len(logs) == t["candidates"] and faults == t["env_failures"]
                and len(used) == t["exposures"] > 0, f"{g} coverage or screening")
        step_path = root / f"{g}_steps.jsonl"
        steps, train_ids = list(records(step_path)), []
        require(len(steps) == t["steps"] > 0, f"{g} optimizer count")
        for j, step in enumerate(steps):
            batch = step["ids"]
            require(step["plan"] == ref and step["group"] == g and step["optimizer_step"] == j+1 and step["policy_step"] == j
                    and 0 < len(batch) == step["batch"] <= p["accumulation"], f"{g} step {j+1}")
            require(math.isfinite(step["loss"]) and math.isfinite(step["grad_norm"]) and step["grad_norm"] > 0
                    and step["learning_rate"] == p["lr"], f"{g} numerical diagnostics")
            if g != "B1":
                require(all(logs[i][0] == j for i in batch), f"{g} stale policy at step {j+1}")
            require(sum(logs[i][1 if g == "A1" else 2] for i in batch) == step["loss_tokens"] > 0,
                    f"{g} supervised token count")
            require(step["teacher_scoring_tokens"] == (0 if g == "B1" else step["loss_tokens"]),
                    f"{g} scoring token count")
            train_ids.extend(batch)
        require(train_ids == used and all(sum(step[key] for step in steps) == t[key]
                for key in ("loss_tokens", "teacher_scoring_tokens")), f"{g} training exposure order or totals")
        ck = project / "checkpoints" / ("formal_" + root.name) / g
        state = (ck / "state.pt").stat().st_size
        exported = sum(f.stat().st_size for f in (ck / "model").glob("*.safetensors"))
        require(state and exported, f"{g} checkpoint/export")
        ver = steps[0]["verification"]
        require(ver["optimizer_excludes_teacher"], f"{g} optimizer")
        def layer(name):
            return name.split(".")[2] if name.startswith("model.layers.") else name
        groups = set(ver["layers"])
        for attr in ("gradient_norms", "fp32_max_delta"):
            require(groups and {layer(n) for n, v in ver[attr].items() if v > 0} == groups, f"{g} {attr}")
        unchanged = groups - {layer(n) for n,v in ver["changed_bf16_elements"].items() if v > 0}
        generated = sum(v[2] for v in logs.values())
        require(t["student_generated_tokens"] == (0 if g == "B1" else generated) and
                t["teacher_generated_tokens"] == (generated if g == "B1" else 0), f"{g} generation")
        require(sha(path) == t["episodes_sha"] and sha(step_path) == t["steps_sha"], f"{g} hashes")
        audit[g] = dict(layers=len(groups), unchanged=sorted(unchanged), bf16=sum(ver["changed_bf16_elements"].values()),
                        cpu=cpu, cpu_n=cpu_n, mean_loss=sum(x["loss"] * x["loss_tokens"] for x in steps)
                        / t["loss_tokens"], peak_grad=max(x["grad_norm"] for x in steps),
                        peak_mem=max(max(x["peak_mib"]) for x in steps),
                        context=sum(x["teacher_context_tokens"] for x in steps),
                        state=state, exported=exported, log_sha=sha(path), steps_sha=sha(step_path))
    return audit


def _check_eval(root, p, manifest, summary, paired):
    require(summary["manifest_checked"] and tuple(summary["groups"]) == GROUPS, "metrics completeness")
    outputs = {}
    ref = sha(root / "plan.json")
    for split in SPLITS:
        data, expected = {}, set(p["eval_ids"][split])
        sec = summary[split]
        for g in GROUPS:
            path = root / f"{g}_{split}.jsonl"
            require(summary["input_sha256"][path.name] == sha(path), f"{g} {split} evaluation digest")
            rows = {}
            for row in records(path):
                i, s = row["task_id"], row["stats"]
                require(i in expected and i not in rows and type(row["success"]) is bool
                        and not s["sample"] and s["turns"] <= p["max_turns"] and s["python_calls"] <= 9
                        and s["generated_tokens"] + s["observation_tokens"] <= p["max_tokens"],
                        f"{g} {split} ID, decoding or limits")
                require(all(row[k] == manifest["tasks"][i][k] for k in ("source", "cluster")),
                        f"{g} {split} source drift")
                require(row["group"] == g and row["plan"] == ref and s["seed"] == 42, f"{g} eval plan")
                _check_masks(row, p)
                rows[i] = {k: row[k] for k in ("success", "grade_method", "stats")}
            require(rows.keys() == expected, f"{g} {split} missing rows")
            data[g] = rows
        missing = {i: [g for g in GROUPS if data[g][i]["stats"]["env_failure"]] for i in expected}
        missing = {i: gs for i, gs in missing.items() if gs}
        common = expected - missing.keys()
        require(common and missing == paired[split]["environment_failures"] and
                len(common) == sec["common_valid"] and len(expected) == sec["assigned"], f"{split} common IDs")
        for g, rows in data.items():
            valid = {i for i in expected if not rows[i]["stats"]["env_failure"]}
            result = sec["groups"][g]
            require(len(expected-valid) == result["environment_failures"], f"{g} environment count")
            for name, items in (("common", common), ("valid", valid)):
                scored = result[name]
                count = sum(rows[i]["success"] for i in items)
                require(scored["tasks"] == len(items) and count == scored["successes"]
                        and scored["success_rate"] == count/len(items), f"{g} {split} success rate")
            if g == "A2":
                continue
            bins = {"unpaired": set(missing), "both_success": set(), "both_fail": set(),
                    "improved": set(), "regressed": set()}
            for i in common:
                a, b = data["A2"][i]["success"], rows[i]["success"]
                bins[("both_success" if a else "both_fail") if a == b else
                     ("improved" if a else "regressed")].add(i)
            comp = sec["paired"][g]
            require(all(sorted(v) == paired[split][g][k] and len(v) == comp["counts"][k]
                        for k, v in bins.items()) and comp["delta"] ==
                    (len(bins["improved"]) - len(bins["regressed"])) / len(common), f"{g} {split} pairing")
        outputs[split] = data
    return outputs


def _comparison(g, test):
    r = test["paired"][g]
    delta, ci = r["delta"], r["cluster_ci95"]
    finding = f"与 {g} 持平" if not delta else f"比 {g} {'高' if delta > 0 else '低'} {abs(delta)*100:.2f} 个百分点"
    interval = ("来源簇不足两个，无法估计区间" if not ci else
                f"聚类区间为 {pp(ci[0])} 至 {pp(ci[1])} 个百分点" +
                ("，覆盖零" if ci[0] <= 0 <= ci[1] else "，未覆盖零"))
    return f"A2 {finding}。{interval}。"


def _final(tag, p, pool_size, training, audit, summary, b, job):
    test = summary["test"]
    s, a = training["A1"], training["A2"]
    result = test["groups"]["A2"]
    lines = ["# DataAgent-OPD 多轮在线蒸馏实验报告", "",
             f'本次 `{tag}` 的正式测试共分派 {test["assigned"]} 题。四组共同有效 {test["common_valid"]} 题，'
             f'来自 {test["common_clusters"]} 个来源簇。A2 在共同任务上答对 {_short(result["common"])}。'
             + _comparison("A1", test), "",
             " ".join(_comparison(g, test) for g in ("B0", "B1")), "",
             "## 任务表现", "",
             "| 组别 | 开发集共同有效 | 测试集共同有效 | 测试集本组有效 | 环境故障（含超时） | 无效输出 | 错误后恢复 |",
             "|---|---|---|---|---:|---:|---|"]
    for g in GROUPS:
        t = test["groups"][g]
        r = t["recovery"]
        lines.append(f'| {g} | {score(summary["dev"]["groups"][g]["common"])} | {score(t["common"])} | '
                     f'{score(t["valid"])} | {t["environment_failures"]}（{t["timeouts"]}） | '
                     f'{t["invalid_outputs"]} | {r["recovered"]}/{r["eligible"]}（{pct(r["rate"])}） |')
    lines.extend(["", "四组使用相同贪心解码，每题一次。共同有效集排除任一组发生环境故障的题目。"
                  "各组有效率只排除本组环境故障，未作答和无效输出仍计失败。每组的全分派上下界见 P3_RESULTS.md。", "",
                  "## 训练设计与实际成本", "",
                  f'从 SmolDataEnvs 的 {pool_size:,} 个冻结训练候选中选取 {p["n"]:,} 题。'
                  f'学生为 {p["student"]}，教师为 {p["teacher"]}。B0 使用原始权重。B1 的教师在真实环境中生成示范，'
                  f'其中 {training["B1"]["exposures"]} 条实际用于离线交叉熵训练。筛选会改变有效任务分布。'
                  "A1、A2 都允许多轮工具调用，仅改变反向 KL 监督的轮次范围。", "",
                  "| 组别 | 候选轨迹 | 训练曝光 | 环境故障 | 学生生成 | 教师生成 | 教师评分上下文 | 教师评分位置 | 监督 token | 更新步 | 墙钟小时 | 逻辑卡时上界 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for g in TRAIN:
        x = training[g]
        lines.append(f'| {g} | {x["candidates"]} | {x["exposures"]} | {x["env_failures"]} | '
                     f'{x["student_generated_tokens"]:,} | {x["teacher_generated_tokens"]:,} | '
                     f'{audit[g]["context"]:,} | {x["teacher_scoring_tokens"]:,} | {x["loss_tokens"]:,} | '
                     f'{x["steps"]} | {x["wall_s"]/3600:.3f} | {x["gpu_hours_upper"]:.3f} |')
    eval_cost = [summary[k]["groups"][g]["cost"] for k in SPLITS for g in GROUPS]
    cpu = sum(v["cpu"] for v in audit.values()) + sum(v["cpu_seconds"]["total"] or 0 for v in eval_cost)
    n_cpu = sum(v["cpu_n"] for v in audit.values()) + sum(v["cpu_seconds"]["n"] for v in eval_cost)
    n_total = p["eval_count"] + sum(v["candidates"] for v in training.values())
    lines.extend(["",
                  f'A2 与 A1 的有效监督量之比为 {a["loss_tokens"]/s["loss_tokens"]:.2f}，'
                  f'训练时长之比为 {a["wall_s"]/s["wall_s"]:.2f}。评分上下文计入提示与工具反馈，'
                  "评分位置只计进行全词表分布比较的目标。监督量、样本选择和算力共同影响结果，不能把差异全归因于多轮信用分配。", "",
                  f'开发与测试共 {p["eval_count"]} 次分派，生成 {sum(c["generated_tokens"]["total"] for c in eval_cost):,} token，'
                  f'含重复预填共 {sum(c["total_tokens"]["total"] for c in eval_cost):,} token。'
                  f'逐题计时合计 {sum(c["wall_seconds"]["total"] for c in eval_cost)/3600:.3f} 小时。'
                  f'正式训练与评测有 {n_cpu}/{n_total} 条沙盒 CPU 计时，累计 {cpu:.2f} 秒。', "",
                  f'预算快照为 UTC `{b["updated_utc"]}`。从首次 SSH 起连续预留上界为 '
                  f'{b["reserved_gpu_hours_upper_bound"]:.2f} 逻辑卡时，累计作业设备时间上界为 '
                  f'{b["job_gpu_hours_upper_bound"]:.2f} 逻辑卡时。两者不可相加。'
                  f'本轮作业状态为 {_job_status(job)}。最终进程退出时间和剩余预算以 runtime_budget.json 为准。', "",
                  "## 证据范围", "",
                  "本实验只使用一次训练随机种子。区间按来源簇有放回重抽 5,000 次，仅刻画测试任务构成带来的不确定性。"
                  "模型更新、运行稳定性和任务成功率分别核验。当前样本无法证明跨种子稳定性，也不能外推到其他工具环境。", "",
                  "详细配对见 paired.json，所有方向的任务变化见 FAILURE_ANALYSIS.md。"
                  "校验记录与证据路径见 EXPERIMENT_AUDIT.md，训练机制与可复核追问见 INTERVIEW_TECHNICAL_NOTES.md。"])
    return lines


def _short(v):
    return f'{v["successes"]}/{v["tasks"]} 题（{pct(v["success_rate"])}）'


def _job_status(job):
    return ("已退出，返回码为 " + str(job["exit_code"])) if "exit_code" in job else "记录中，尚无进程退出码"


def _category(row):
    s = row["stats"]
    if s["env_failure"]:
        return "环境超时" if s["timeout"] else "其他环境故障"
    if row["success"]:
        return "成功"
    if s["token_limit"]:
        return "长度用尽"
    if s["turn_limit"]:
        return "轮次用尽"
    if s["invalid_output"] or row["grade_method"] == "invalid":
        return "无效提交"
    if s["python_errors"]:
        return "错后运行成功仍失分" if s["corrected"] else "报错后未修正"
    return "无执行错误仍失分"


def _behavior(row):
    s = row["stats"]
    return f'{_category(row)}，{s["turns"]} 轮，执行 {s["python_calls"]} 次，报错 {s["python_errors"]} 次'


def _failure(tag, data, summary, paired):
    result = summary["test"]
    counts = {g: Counter(map(_category, rows.values())) for g, rows in data.items()}
    lines = ["# 失败与退化分析", "",
             f'运行 `{tag}`。下表覆盖正式测试中每组分派的 {result["assigned"]} 题。'
             "各行按表中顺序互斥归类，描述可见现象。仅凭判分失败无法区分代码逻辑、数据解释、答案格式或参考标签问题。", "",
             "| 轨迹类别 | B0 | B1 | A1 | A2 |", "|---|---:|---:|---:|---:|"]
    for category in ("环境超时", "其他环境故障", "成功", "长度用尽", "轮次用尽", "无效提交",
                     "错后运行成功仍失分", "报错后未修正", "无执行错误仍失分"):
        lines.append(f"| {category} | " + " | ".join(str(counts[g][category]) for g in GROUPS) + " |")
    lines.extend(["", "## 执行错误后的恢复", "",
                  "分母是本组环境正常且 Python 至少一次非零退出的任务。"
                  "只有后续助手轮次实际成功执行 Python 且最终答对才计为恢复。并列调用在同一轮产生，不能据此认定读到了报错。", "",
                  "| 组别 | 有错题 | 错后执行成功 | 最终恢复 | 恢复率 | 有错题来源数 |",
                  "|---|---:|---:|---:|---:|---:|"])
    for g in GROUPS:
        r = result["groups"][g]["recovery"]
        lines.append(f'| {g} | {r["eligible"]} | {r["corrected"]} | {r["recovered"]} | {pct(r["rate"])} | '
                     f'{len(r["errors_by_source"])} |')
    a1, a2 = (result["groups"][g]["recovery"] for g in ("A1", "A2"))
    same = set(a1["eligible_ids"]) & set(a2["eligible_ids"])
    lines.extend(["", f'A1 与 A2 同时发生 Python 执行错误的任务有 {len(same)} 题。'
                  f'其中 A1 恢复 {len(same.intersection(a1["recovered_ids"]))} 题，'
                  f'A2 恢复 {len(same.intersection(a2["recovered_ids"]))} 题。'
                  "该交集是按模型行为形成的事后子集，不能直接推断因果效果。", "",
                  "## 正式测试逐题变化", "",
                  "以下按 ID 排序列出全部变化，未按案例好坏筛选。共同成功、共同失败及未配对的完整 ID 见 paired.json。"])
    for g in GROUPS[:-1]:
        diffs = paired["test"][g]
        lines.extend(["", f"### A2 相对 {g}", "",
                      f'共同成功 {len(diffs["both_success"])} 题，共同失败 {len(diffs["both_fail"])} 题，'
                      f'环境故障未配对 {len(diffs["unpaired"])} 题。', ""])
        for key, label in (("improved", "改善"), ("regressed", "退化")):
            lines.append(f'- {label} {len(diffs[key])} 题，任务 ID 为 {ids(diffs[key])}。')
    changed = sorted(paired["test"]["A1"]["improved"] + paired["test"]["A1"]["regressed"])
    if changed:
        lines.extend(["", "### 首轮与全程监督间的行为差异", "",
                      "| 任务 ID | A1 | A2 |", "|---|---|---|"])
        for i in changed:
            lines.append(f'| `{i}` | {_behavior(data["A1"][i])} | {_behavior(data["A2"][i])} |')
    lines.extend(["", "## 复核边界", "",
                  "按任务 ID 在相应组的 test.jsonl 中核对原始动作、工具返回、停止原因与判分方法。"
                  "分析仅描述终评结果，不将测试答案写回训练数据。任何评分器争议应按统一版本复核，保留原始结果。"])
    return lines


def _audit(root, p, manifest, training, audit, b, job, smoke, kernel):
    ck = smoke["checkpoint"]
    lines = ["# 实验审计与可复核证据", "",
             f'证据根目录为 `runs/p3/{root.name}/`。冻结计划 SHA-256 为 `{sha(root / "plan.json")}`。'
             f'核对了方案中 {len(p["hashes"])} 份源文件、依赖清单及数据清单，校验每条训练与评测记录的计划指纹。', "",
             "## 数据和评测隔离", "",
             f'使用 `{manifest["dataset"]}` 修订 `{manifest["revision"]}`。'
             "按冻结清单复核训练、开发、测试两两之间的 ID、来源、簇和文件摘要交集均为空。"
             "文件级 SHA-256 不能排除改编码、重排行和预训练记忆。训练任务 ID 与已排除短测 ID 无交集。"
             "核对了八份终评日志的原始哈希、ID、组别、来源、解码和配对分类。"
             "本次审计信任保存的判分，未重新打开测试标签或运行模型。", "",
             "## 更新与成本", "",
             "每条轨迹按区间重建角色，逐项核对真实生成长度、EOS 与观察范围。按 optimizer step 复查任务消费顺序、"
             "策略步号和有效监督位置。B1 限定环境正常、至少一次成功执行 Python 且答对的教师示范。", "",
             "| 组别 | 按 token 加权平均损失 | 最大裁剪前梯度范数 | 首步 FP32 更新层组 | 首步 BF16 变化元素 | 首步 BF16 未变层组 | 分步记录最高 allocated MiB | 恢复点 GiB | 导出权重 GiB |",
             "|---|---:|---:|---:|---:|---|---:|---:|---:|"]
    for g in TRAIN:
        a = audit[g]
        lines.append(f'| {g} | {a["mean_loss"]:.6g} | {a["peak_grad"]:.4g} | {a["layers"]} | {a["bf16"]:,} | '
                     f'{ids(a["unchanged"])} | {a["peak_mem"]:.1f} | {a["state"]/2**30:.3f} | {a["exported"]/2**30:.3f} |')
    lines.extend(["", "层组按共享嵌入、每个解码层及末端归一化统计，每组至少有一个张量出现非零梯度和可测的 FP32 变化。"
                  "这一口径不能证明组内每个元素都发生变化。B1 的交叉熵和 OPD 的反向 KL 不能直接比较大小。", "",
                  f'三组共同的学生初值为 `{p["student_hash"]}`。教师前后均为 `{p["teacher_hash"]}`。'
                  "以上为运行时命名参数的 SHA-256，并非权重分片的文件摘要。"])
    for g in TRAIN:
        a = audit[g]
        lines.extend(["", f'### {g}', "",
                      f'- 训练后学生 `{training[g]["student_after"]}`',
                      f'- 轨迹文件 `{a["log_sha"]}`',
                      f'- 更新日志 `{a["steps_sha"]}`',
                      f'- 训练状态和推理导出分别位于 `checkpoints/formal_{root.name}/{g}/state.pt` 与同级 `model/`。'])
    lines.extend(["", "## 数值与恢复边界", "",
                  f'短测 `{p["smoke_run"]}` 保存和恢复校验耗时分别为 {ck["seconds"]:.2f}、{ck["restore_validate_s"]:.2f} 秒。'
                  "核对了学生、Adam 一二阶矩和随机状态的匹配标志。"
                  f'分块损失核验的最大绝对误差为 {max(x["loss_error"] for x in kernel):.3g}，'
                  f'梯度最大相对 L2 误差为 {max(max(x["gradient_relative_errors"]) for x in kernel):.3g}。'
                  "这些是 P2 诊断数据。正式评测按脚本从主参数还原 BF16 权重并比对摘要。"
                  "本报告只检查恢复文件和导出的存在与字节数，未再次反序列化或跨节点恢复。", "",
                  "## 预算与历史", "",
                  f'账本更新时间为 `{b["updated_utc"]}`，硬截止为 `{b["hard_deadline_utc"]}`，'
                  f'窗口累计 {b["used_wall_seconds"]/3600:.3f} 小时。'
                  f'按连续预留口径剩余 {b["remaining_seconds"]/3600:.3f} 小时。'
                  f'当前进程状态为 {_job_status(job)}。生成报告时未退出的作业可能还有少量收尾开销。', "",
                  "| 阶段 | 窗口小时 | 记录作业数 | 非零返回码次数 |",
                  "|---|---:|---:|---:|"])
    for stage, seconds in b["stage_wall_seconds"].items():
        jobs = [j for j in b["jobs"] if j["stage"] == stage]
        lines.append(f'| {stage} | {seconds/3600:.4f} | {len(jobs)} | '
                     f'{sum(j.get("exit_code") not in (None, 0) for j in jobs)} |')
    lines.extend(["", "阶段窗口和连续预留口径的差异包括暂停。逻辑设备分配及作业时长上界无法代表实际 GPU 核心忙碌时间。"
                  "B1 组耗时可能包含 B0 首题。发生过恢复时，单组日志只统计保留的进度，全部尝试以预算账本为准。", "",
                  "## 本轮输入摘要", ""])
    for name in ("training.json", "summary.json", "paired.json", "P3_RESULTS.md"):
        lines.append(f"- `{name}`  SHA-256 `{sha(root/name)}`")
    return lines


def _interview(tag, p, training, audit, summary):
    t = summary["test"]
    a, b = training["A2"], training["A1"]
    return ["# 技术面试复盘", "", f"运行 `{tag}`，训练种子 {p['seed']}。", "",
            "## 为什么用学生自己的轨迹", "",
            "读取表头、生成代码、处理异常和提交答案是连续决策。学生误用列名时，下一轮要依据实际错误做选择。"
            "B1 在教师成功轨迹上拟合目标 token，可能缺少学生常见的失败前缀。A2 让当前学生先与环境交互，"
            "冻结教师再沿学生真实前缀给出下一 token 的完整分布。任务判分不提供策略梯度。", "",
            "## 如何避免旧策略和目标错位", "",
            f'每次更新最多累积 {p["accumulation"]} 个微批，微批大小为 {p["micro_batch"]}，'
            f'学习率 {p["lr"]:.2g}。生成与训练使用同一 BF16 学生。采样记录中的 policy_step 必须等于更新前的步号。'
            f'每题上限 {p["max_turns"]} 轮、{p["max_tokens"]} 个后缀 token，包含工具反馈和续轮模板。'
            "A1 和 A2 都保留完整交互权限。上游示例首轮开关同时关闭工具，本实验只改变监督位置。", "",
            "令 S 为被选中的目标位置。对每个 i∈S，在位置 i−1 的隐状态计算学生与教师分布。"
            "目标为 ΣᵢΣᵥ p学生(v) [log p学生(v) − log p教师(v)] / |S|。"
            "TRL 广义 JSD 取 β=1、温度 1，分块遍历全词表。不同长度的微批按有效目标数加权。", "",
            "角色 0 的提示、工具观察和分隔符仍在注意力上下文中。角色 1 进入 A1，所有正角色进入 A2。"
            "实际生成的结束符按角色保留。按 token ID 一律去掉与填充值相同的结束符会漏掉真实目标。"
            "不会把学生文本解码后重新分词再让教师评分。", "",
            "## 如何在有限单卡显存下更新全部语言参数", "",
            "学生语言模型 1,881,825,088 个参数，教师语言模型 8,953,803,264 个。"
            "学生前向和生成在 0 号逻辑卡，教师按层置于 1、2 号卡。冻结教师输出矩阵另置于 0 号卡，"
            "在选中的位置按块投影。3 至 7 号卡分开放置 FP32 主参数与 AdamW 状态。"
            "这是单进程手工分配，未直接运行上游单卡 Trainer。视觉和 MTP 模块没有参加训练。", "",
            f'A2 首步在 {audit["A2"]["layers"]} 个层组记录到 FP32 变化，'
            f'BF16 前向权重改变 {audit["A2"]["bf16"]:,} 个元素。舍入可能掩盖很小的单步更新。'
            "验证时结合梯度、主参数差、低精度权重、优化器计数与教师摘要，不能仅看反传是否结束。", "",
            "## 怎样回答结果是否值得", "",
            _comparison("A1", t) + f' A1 和 A2 分别监督 {b["loss_tokens"]:,} 与 {a["loss_tokens"]:,} 个目标，'
            f'耗时 {b["wall_s"]/3600:.3f} 和 {a["wall_s"]/3600:.3f} 小时。'
            "先看共同任务上的改善和退化，再看来源相关性、成本和不同错误分母。"
            "单一训练种子无法衡量重复训练的方差。训练 loss 变化本身不能回答任务成功率是否提高。"]


def finish(root):
    """Validate first. A partial run never acquires a new set of final reports."""
    root = Path(root).resolve()
    project = root.parents[2]
    require(root.parent == project/"runs/p3" and re.fullmatch(r"p3_[0-9]+", root.name), "run path")
    p = read(root / "plan.json")
    require(sha(root / "plan.json") == sha(project / "configs/formal.json"), "plan digest")
    manifest = read(project / "manifests/data_manifest.json")
    pool = _check_plan(project, p, manifest)
    smoke = read(project / "runs/p2" / p["smoke_run"] / "summary.json")
    kernel = read(project / "runs/p2/kernel_pass.json")
    require(len(kernel) == 4 and all(smoke["checkpoint"][k] is True for k in
            ("actor_match", "moments_match", "rng_match")) and smoke["run"] == p["smoke_run"], "P2 checks")
    b = read(project / "runtime_budget.json")
    jobs = [j for j in b["jobs"] if j["stage"] == "P3" and
            (j.get("tag") == root.name or j.get("progress", {}).get("original_run") == root.name)]
    require(jobs, "unknown P3 run in ledger")
    summary, paired, training = (read(root / name) for name in ("summary.json", "paired.json", "training.json"))
    require(set(training) == set(TRAIN) and (root / "P3_RESULTS.md").stat().st_size > 0, "P3 results")
    require(summary["bootstrap"] == dict(seed=42, draws=5000, unit="cluster"), "bootstrap method")
    audit = _check_training(root, project, p, training, manifest)
    data = _check_eval(root, p, manifest, summary, paired)
    reports = {
        "FINAL_REPORT.md": _final(root.name, p, pool, training, audit, summary, b, jobs[-1]),
        "EXPERIMENT_AUDIT.md": _audit(root, p, manifest, training, audit, b, jobs[-1], smoke, kernel),
        "FAILURE_ANALYSIS.md": _failure(root.name, data["test"], summary, paired),
        "INTERVIEW_TECHNICAL_NOTES.md": _interview(root.name, p, training, audit, summary),
    }
    for name, lines in reports.items():
        tmp = root / (name + ".partial")
        tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    for name in reports:
        (root / (name + ".partial")).replace(root / name)
