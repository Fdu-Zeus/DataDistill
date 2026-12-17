"""T0 supplement: independent CPU analysis. Run from the R1 project root.

Evidence is read from the frozen manifests, R1 and R2 first-attempt logs and the
separate T0 supplement. No raw answer, question, code, or tool output is exported.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import sys

HERE = Path(__file__).resolve().parent
D = HERE.parent if HERE.name == "scripts" else HERE
if D.name == "t0":
    D = D.parent
if (D / "scripts" / "r2analysis.py").is_file():
    sys.path.insert(0, str(D / "scripts"))
import r2analysis as a

STUDENTS = a.GROUPS
FIVE = ("T0",) + STUDENTS
EXTRA = (("A2","T0"), ("B1","T0"), ("A1","T0"), ("T0","B0"), ("B0","T0"))
KINDS = {"teacher_only": "仅教师答对", "student_only": "仅学生答对",
         "both_fail": "共同失败", "both_success": "共同成功"}
FAIL = {"environment":"环境故障", "success":"答对", "turn_limit":"轮数耗尽",
        "token_limit":"后缀耗尽", "invalid":"无效或无作答", "miss":"作答未判对"}
TARGETS = {"test": "正式测试集", "dev": "开发集"}
check, read, sha, div = a.check, a.read, a.sha, a.ratio
val, frac, score, pct = a.val, a.frac, a.score, a.pct


def _finite(v):
    return type(v) in (int,float) and math.isfinite(v) and v >= 0


def _outcome(row):
    if row["env_failure"]:
        return "environment"
    if row["success"]:
        return "success"
    if row["turn_limit"] or row["token_limit"]:
        return row["stop_reason"]
    if row["invalid_output"] or not row["answered"]:
        return "invalid"
    return "miss"


def _load(d, group, split, ids, manifest, hashes, lock, supplement, weight, expected, prompts):
    teacher = group == "T0"
    path = (d/"t0" if teacher else d)/"eval"/f"{group}_{split}.jsonl"
    name = str(path.relative_to(d).as_posix())
    if expected == 0 and not path.is_file():
        return {}
    rows = {}
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for line, buf in enumerate(stream, 1):
            h.update(buf)
            raw = json.loads(buf)
            i = raw["task_id"]
            check(i in ids and i not in rows, f"{name}:{line} duplicate or unknown task")
            check(raw["group"] == group and raw["plan"] == lock["plan"] and
                  raw["weight_hash"] == weight, f"{name}:{line} weight or plan")
            check(raw["split"] == split and raw.get("run",d.name) == d.name, f"{name}:{line} run/split")
            check(all(raw[k]==manifest[i][k] for k in ("source","cluster")), f"{name}:{line} manifest")
            check(ids[line-1] == i and raw["ordinal"] == line-1, f"{name}:{line} order")
            row = a._episode(raw, hashlib.sha256(buf).hexdigest(), line)
            prompt = tuple(raw["input_ids"][:row["prompt_tokens"]])
            check(prompt and prompts.setdefault(i,prompt) == prompt, f"{name}:{line} prompt changed")
            check(all(_finite(row[k]) for k in ("generation_seconds","tool_seconds","wall_seconds")),
                  f"{name}:{line} invalid time")
            if teacher:
                check(raw["supplement"] == supplement and type(raw["replica"]) is int and
                      raw["replica"] in (1,6), f"{name}:{line} T0 supplement or replica")
                start, end = raw["begin_wall"], raw["end_wall"]
                check(_finite(start) and _finite(end) and end > start, f"{name}:{line} T0 clock")
                row.update(replica=raw["replica"], begin_wall=start, end_wall=end)
            row.update(episode_tokens=row["prompt_tokens"]+row["suffix"], outcome=_outcome(row),
                       difficulty=manifest[i].get("difficulty","unknown"))
            rows[i] = row
    hashes[name] = h.hexdigest()
    check(len(rows)==expected, f"{name} completion count")
    return rows


def _augment(b, rows):
    n = len(rows)
    check(b["n"] == n, "behavior denominator")
    b.update(mean_python=div(b["python_calls"],n),
             mean_episode=div(sum(x["episode_tokens"] for x in rows),n),
             mean_suffix=div(sum(x["suffix"] for x in rows),n),
             submit_rate=div(b["submitted"],n), answer_rate=div(b["answered"],n),
             repeat_code_rate=div(b["repeat_code"],n), repeat_error_rate=div(b["repeat_error"],n),
             correction_rate=div(b["corrected"],b["error_episodes"]),
             failures=dict(Counter(x["outcome"] for x in rows if not x["success"])))


def _cost(rows):
    n = len(rows)
    r = {k:sum(x[k] for x in rows) for k in ("generated_tokens","episode_tokens","total_tokens",
         "generation_seconds","tool_seconds","wall_seconds","observation_tokens","input_tokens")}
    r.update(n=n, generated_per_second=div(r["generated_tokens"],r["generation_seconds"]),
             mean_generation_s=div(r["generation_seconds"],n), mean_tool_s=div(r["tool_seconds"],n),
             mean_wall_s=div(r["wall_seconds"],n), wall_s_per_success=div(r["wall_seconds"],sum(x["success"] for x in rows)))
    return r


def _cohort(data, comparisons):
    reference = data["B0"]
    check(all(x.keys()==reference.keys() for x in data.values()), "group coverage")
    excluded = {i:{g:v[i]["fault"] for g,v in data.items() if v[i]["env_failure"]} for i in sorted(reference)}
    excluded = {i:r for i,r in excluded.items() if r}
    common = sorted(set(reference)-excluded.keys())
    stats, pairs = a._paired(data,common,comparisons)
    groups = {}
    for g, rows in data.items():
        x = groups[g] = a._group(rows,common)
        own = [r for r in rows.values() if not r["env_failure"]]
        matched = [rows[i] for i in common]
        _augment(x["behavior"],own)
        _augment(x["common_behavior"],matched)
        x.update(model_failures=len(own)-x["valid"]["ok"], common_failures=len(matched)-x["common"]["ok"],
                 assigned_cost=_cost(rows.values()),common_cost=_cost(matched))
        check(x["faults"]+x["model_failures"]+x["valid"]["ok"]==len(reference), "outcome accounting")
    return (dict(assigned=len(reference),common_n=len(common),groups=groups,pairs=stats,exclusions=excluded,
                 clusters=len({reference[i]["cluster"] for i in common})),
            dict(common_ids=common,excluded=excluded,pairs=pairs))


def _distill(panel):
    pairs = panel["pairs"]
    anchor = pairs["T0-B0"]
    d, ci = anchor["delta_pp"], anchor["ci95_pp"]
    if d is None:
        reason = "没有共同有效任务"
    elif d <= 0:
        reason = "教师成功率未超过原始学生"
    elif d < 5:
        reason = "教师相对原始学生的差值小于 5 个百分点"
    elif ci is None or ci[0] <= 0:
        reason = "来源簇区间不可估计或下界不大于零"
    else:
        reason = None
    students = {}
    for g in STUDENTS:
        net = 0 if g=="B0" else pairs[g+"-B0"]["net"]
        students[g] = dict(gain_pp=div(100*net,panel["common_n"]),
                           remaining_pp=div(100*(anchor["net"]-net),panel["common_n"]),
                           gap_closure=div(net,anchor["net"]) if g!="B0" and reason is None else None)
    return dict(teacher_gain_pp=d,teacher_ci95_pp=ci,report_gap_closure=reason is None,
                gap_closure_reason=reason,students=students)


def _describe(ids, teacher, student):
    def counts(values):
        return dict(sorted(Counter(values).items(),key=lambda x:(-x[1],str(x[0]))))
    return dict(n=len(ids),by_source=counts(teacher[i]["source"] for i in ids),
                by_cluster=counts(teacher[i]["cluster"] for i in ids),
                by_difficulty=counts(teacher[i]["difficulty"] for i in ids),
                teacher_outcomes=counts(teacher[i]["outcome"] for i in ids),
                student_outcomes=counts(student[i]["outcome"] for i in ids))


def _distribution(data,pairs):
    dist, ids = {}, {}
    for g in STUDENTS:
        b = pairs["pairs"][g+"-T0"]
        kinds = ids[g] = dict(teacher_only=b["regressed"],student_only=b["improved"],
                                 both_fail=b["both_fail"],both_success=b["both_success"])
        dist[g] = {k:_describe(v,data["T0"],data[g]) for k,v in kinds.items()}
        check(sum(len(v) for v in kinds.values())==len(pairs["common_ids"]), "teacher partition")
    unanimous = {}
    for i in pairs["common_ids"]:
        key = "".join("1" if data[g][i]["success"] else "0" for g in FIVE)
        unanimous.setdefault(key,[]).append(i)
    pairs.update(teacher_vs_student=ids,patterns=unanimous,pattern_order=FIVE)
    return dist


def _turn_change(old,new):
    common = sorted(i for i in old["A2"] if all(not v[i]["env_failure"]
                                                for data in (old,new) for v in data.values()))
    own, signals = {}, {}
    for rnd, data in (("r1",old),("r2",new)):
        valid = [x for x in data["A2"].values() if not x["env_failure"]]
        own[rnd] = a._count(sum(x["turn_limit"] for x in valid),len(valid))
        signals[rnd] = {i:dict(cluster=data["A2"][i]["cluster"],success=data["A2"][i]["turn_limit"])
                        for i in common}
    stats, pairs = a._paired(signals,common,[("r2","r1")])
    p, b = stats["r2-r1"], pairs["r2-r1"]
    own["paired"] = dict(n=len(common),r1=p["regressed"]+p["both_success"],r2=p["improved"]+p["both_success"],
                         new=p["improved"],relieved=p["regressed"],both=p["both_success"],
                         neither=p["both_fail"],delta_pp=p["delta_pp"],ci95_pp=p["ci95_pp"],
                         clusters=p["clusters"])
    return own,dict(new=b["improved"],relieved=b["regressed"],both=b["both_success"],neither=b["both_fail"])


def _example(data, ids, names):
    if not ids:
        return None
    def size(i):
        return sum(data[g][i]["turns"] for g in names)
    median = statistics.median(size(i) for i in ids)
    i = min(ids,key=lambda i:(abs(size(i)-median),i))
    return dict(task_id=i,n=len(ids),source=data[names[0]][i]["source"],
                groups={g:dict(outcome=data[g][i]["outcome"],fault=data[g][i]["fault"],
                               stop=data[g][i]["stop_reason"],trace=data[g][i]["_trace"]) for g in names})


def _examples(data, pairs):
    return dict(environment={g:_example(data, sorted(i for i,r in rows.items() if r["env_failure"]),(g,))
                             for g,rows in data.items()},
                contrasts={g:{k:_example(data,ids,("T0",g)) for k,ids in bins.items() if k!="both_success"}
                           for g,bins in pairs["teacher_vs_student"].items()})


def _window(start,end,n):
    check(math.isfinite(start) and math.isfinite(end) and end>start and n>0,"timing span")
    return dict(start=start,end=end,n=n,wall_s=end-start,episodes_per_hour=n*3600/(end-start))


def _throughput(d, panels, hashes):
    progress = d/"logs/progress.jsonl"
    rows = []
    if progress.is_file():
        with progress.open("rb") as f:
            for line in f:
                event = json.loads(line)
                if event.get("phase") in ("loading_eval","evaluate_dev","evaluate_test","finished_eval"):
                    rows.append(event)
    groups = {}
    for g in STUDENTS:
        recs = [x for x in rows if x["group"]==g]
        begin = [x["at"] for x in recs if x["phase"].startswith("evaluate_")]
        end = [x["at"] for x in recs if x["phase"]=="finished_eval"]
        loading = [x["at"] for x in recs if x["phase"]=="loading_eval"]
        n = sum(len(v[g]) for v in panels.values())
        if begin and end and min(begin)<max(end) and len(begin)>=n:
            groups[g] = _window(min(begin),max(end),n)
            if loading and min(loading)<=min(begin):
                groups[g]["including_load_s"] = max(end)-min(loading)
    teacher = [x for v in panels.values() for x in v.get("T0",{}).values()]
    replicas = {}
    for device in sorted({x["replica"] for x in teacher}):
        times = sorted((x["begin_wall"],x["end_wall"]) for x in teacher if x["replica"]==device)
        check(all(b[0]>=p[1] for p,b in zip(times,times[1:])), "same teacher replica overlapping jobs")
        replicas[str(device)] = _window(times[0][0],times[-1][1],len(times))
    groups["T0"] = _window(min(x["begin_wall"] for x in teacher),max(x["end_wall"] for x in teacher),len(teacher))
    by_split = {}
    for split,data in panels.items():
        if data.get("T0"):
            rows_t0 = data["T0"].values()
            by_split[split] = _window(min(x["begin_wall"] for x in rows_t0),
                                      max(x["end_wall"] for x in rows_t0),len(rows_t0))
    overall = None
    if set(groups)==set(FIVE):
        overall = _window(min(x["start"] for x in groups.values()),max(x["end"] for x in groups.values()),
                          sum(x["n"] for x in groups.values()))
    events = [{k:r[k] for k in ("group","phase","at","cursor","target") if k in r} for r in rows]
    hashes["selected_evaluation_events"] = hashlib.sha256(a._dump(events).encode()).hexdigest()
    return dict(groups=groups,replicas=replicas,teacher_by_split=by_split,overall=overall),events

def _summary_table(split):
    four, five = split["four"], split.get("five")
    panel = five or four
    lines = [f'每组分派 {panel["assigned"]} 道。原四组共同有效 {four["common_n"]} 道，'
             f'分属 {four["clusters"]} 个来源簇。']
    if five:
        dropped = split["new_exclusions"]
        lines.append(f'五组共同有效 {five["common_n"]} 道，分属 {five["clusters"]} 个来源簇。'
                     f'教师故障使原交集另外减少 {len(dropped)} 道。')
    else:
        lines.append(f'T0 开发题已完成 {split["teacher_attempts"]} 道，未形成完整分区，仅列学生结果。')
    lines.extend(["", "| 模型 | 四组共同 | 五组共同 | 自身有效 | 全部分派保守 | 环境故障（含超时） | 模型失败 |",
                  "|---|---|---|---|---|---:|---:|"])
    for g,x in panel["groups"].items():
        own4 = score(four["groups"][g]["common"]) if g in STUDENTS else "—"
        own5 = score(x["common"]) if five else "—"
        lines.append(f'| {g} | {own4} | {own5} | {score(x["valid"])} | {score(x["conservative"])} | '
                     f'{x["faults"]}（{x["timeouts"]}） | {x["model_failures"]} |')
    lines.extend(["","### 原四组对照"]+a._pairs_table(four))
    if five:
        keys = ("A2-B0","A2-B1","A2-A1","A2-T0","B1-T0","A1-T0","T0-B0","B1-B0","A1-B0")
        lines.extend(["","### 五组同题对照"]+a._pairs_table({"pairs":{k:five["pairs"][k] for k in keys}}))
    lines.extend(["", "### 故障和分母变动"]+a._exclusions(panel))
    if split["new_exclusions"]:
        lines.extend(["", "仅因加入教师而退出交集的任务为 " + "、".join(f"`{i}`" for i in split["new_exclusions"])+"。"])
    return lines


def _distill_table(five):
    z = five["distillation"]
    anchor = five["pairs"]["T0-B0"]
    lines = ["## 蒸馏后的差距","",
             f'在五组共同有效的 {five["common_n"]} 道测试题上，T0 减 B0 为 {val(z["teacher_gain_pp"])} 个百分点，'
             f'配对 95% 区间为 {a._ci(anchor)} 个百分点。', "",
             "| 学生 | 学生减 B0（百分点） | T0 减学生（百分点） | Gap Closure |","|---|---:|---:|---:|"]
    for g,v in z["students"].items():
        lines.append(f'| {g} | {val(v["gain_pp"])} | {val(v["remaining_pp"])} | {pct(v["gap_closure"])} |')
    lines.extend(["", "Gap Closure 为 (学生成功率 − B0 成功率) / (T0 成功率 − B0 成功率)。"
                  "当 T0 比 B0 高至少 5 个百分点，且该差值的来源簇配对区间下界严格大于零时，才列出三种训练方法的比值。"
                  "比值可负、也可超过 100%，只描述观察到的差距变化。教师剩余差距为负表示学生在该样本上答对更多。"])
    if not z["report_gap_closure"]:
        lines.extend(["", f'本次未报告比值，原因是{z["gap_closure_reason"]}。'])
    lines.extend(["","### 教师和学生的分歧","",
                  "下表按每对师生划分全部五组共同有效题。每行列出该类别最多的三个来源及题数，"
                  "按题数降序、来源名升序排列。列出的来源数不等于独立来源簇数。", "",
                  "| 学生 | 分类 | 题数 | 来源簇数 | 主要来源 | 失败类型与题数 |",
                  "|---|---|---:|---:|---|---|"])
    for g,kinds in five["distribution"].items():
        for k,b in kinds.items():
            sources = "、".join(f'`{str(s).replace("|","｜")}` {n}' for s,n in list(b["by_source"].items())[:3]) or "—"
            desc = []
            for label,which in (("T0","teacher_outcomes"),(g,"student_outcomes")):
                issues = "、".join(f"{FAIL[reason]} {n}" for reason,n in b[which].items() if reason!="success")
                if issues:
                    desc.append(label+" "+issues)
            lines.append(f'| {g} | {KINDS[k]} | {b["n"]} | {len(b["by_cluster"])} | {sources} | {"，".join(desc) or "—"} |')
    p = five["patterns"]
    lines.extend(["", f'五组全部失败 {p.get("00000",0)} 题，仅教师成功 {p.get("10000",0)} 题，'
                  f'仅教师失败 {p.get("01111",0)} 题。各学生可能在同一道题上失误，跨行不能直接相加。'
                  "完整来源、来源簇、难度与失败分类见 results.json，ID 清单及五组成功模式见 paired.json。"])
    return lines


def _behaviors(panel):
    lines = ["### 交互行为","",
             "主表按各模型自身无环境故障的轨迹统计。Python 执行错误按返回非零状态码的执行次数计。"
             "报错后在较晚的助手轮恢复成功执行记为修正，修正且最终答对记为恢复。二者都用有执行错误的轨迹作分母。", "",
             "| 模型 | 有效轨迹 | 轮数均值 / 中位数 | 题均 Python 次数 | 执行错误 / 已执行 | 修正 / 有错题 | 恢复 / 有错题 |",
             "|---|---:|---:|---:|---|---|---|"]
    groups = panel["groups"]
    for g,x in groups.items():
        b = x["behavior"]
        lines.append(f'| {g} | {b["n"]} | {val(b["mean_turns"])} / {val(b["median_turns"])} | {val(b["mean_python"])} | '
                     f'{frac(b["python_errors"],b["python_calls"])} | {frac(b["corrected"],b["error_episodes"])} | '
                     f'{frac(b["recovered"],b["error_episodes"])} |')
    lines.extend(["", "| 模型 | 显式提交 | 含纯文本在内的作答 | 后缀耗尽 | 轮数耗尽 | 重复代码 | 重复报错 |",
                  "|---|---|---|---|---|---|---|"])
    for g,x in groups.items():
        b = x["behavior"]
        cols = ("submitted","answered","token_limit","turn_limit","repeat_code","repeat_error")
        lines.append("| "+g+" | "+" | ".join(frac(b[k],b["n"]) for k in cols)+" |")
    lines.extend(["", "本表各比例的分母均为自身有效题。显式提交按调用 submit_answer 计，答案是否正确由判分器另行判断。"
                  "重复代码要求后续助手轮实际执行相同代码，只统一换行并去除首尾空白。重复报错要求后续轮出现相同的非空报错末行，折叠空白。"
                  "终止原因按日志互斥记账，另记录同时到达第十轮且用满 4,096 个后缀 token 的轨迹。"
                  "无法再插入一整条观察时也可能记录为后缀耗尽。", "",
                  "| 模型 | 题均生成 token | 题均后缀 | 题均完整轨迹 | 题均含重复预填的处理量 | 同时到达两条边界 |",
                  "|---|---:|---:|---:|---:|---:|"])
    for g,x in groups.items():
        b = x["behavior"]
        lines.append(f'| {g} | {val(b["mean_generated"])} | {val(b["mean_suffix"])} | {val(b["mean_episode"])} | '
                     f'{val(b["mean_total"])} | {b["reached_both"]} |')
    lines.extend(["", "完整轨迹的初始提示只计一次，后缀含生成、工具观察和后续模板。"
                  "处理量将每轮重新输入的前缀与该轮生成相加。两种计数均非硬件浮点运算量。", "",
                  f'为排除故障分母差异，下表用 {panel["common_n"]} 道共同有效题复核主要行为。', "",
                  "| 模型 | 题均轮数 | 题均执行 | 错误 / 执行 | 恢复 / 有错题 | 提交 | 后缀耗尽 | 轮数耗尽 |",
                  "|---|---:|---:|---|---|---|---|---|"])
    for g,x in groups.items():
        b = x["common_behavior"]
        lines.append(f'| {g} | {val(b["mean_turns"])} | {val(b["mean_python"])} | {frac(b["python_errors"],b["python_calls"])} | '
                     f'{frac(b["recovered"],b["error_episodes"])} | {frac(b["submitted"],b["n"])} | '
                     f'{frac(b["token_limit"],b["n"])} | {frac(b["turn_limit"],b["n"])} |')
    lines.extend(["", "### 生成与工具成本","",
                  f'同一批 {panel["common_n"]} 道共同有效题。耗时为单题均值，生成速度为生成总 token 除以生成调用总秒数，含模型预填。'
                  "每成功题秒数为每组共同有效轨迹的总耗时除以该组答对题数，含失败尝试。", "",
                  "| 模型 | 题均生成 token | 题均完整轨迹 | 推理秒 | 工具秒 | 端到端秒 | 生成 token/秒 | 每成功题秒数 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for g,x in groups.items():
        b,c = x["common_behavior"],x["common_cost"]
        lines.append(f'| {g} | {val(b["mean_generated"])} | {val(b["mean_episode"])} | {val(c["mean_generation_s"])} | '
                     f'{val(c["mean_tool_s"])} | {val(c["mean_wall_s"])} | {val(c["generated_per_second"])} | '
                     f'{val(c["wall_s_per_success"])} |')
    lines.extend(["", "下表计入全部分派，含环境故障。耗时为各题之和，含并发重叠。端到端还包括沙盒启动和评分等开销。","",
                  "| 模型 | 生成 token | 推理秒合计 | 工具秒合计 | 逐题端到端秒合计 |", "|---|---:|---:|---:|---:|"])
    for g,x in groups.items():
        c = x["assigned_cost"]
        lines.append(f'| {g} | {c["generated_tokens"]:,} | {c["generation_seconds"]:.2f} | '
                     f'{c["tool_seconds"]:.2f} | {c["wall_seconds"]:.2f} |')
    return lines


def _example_text(x):
    if not x:
        return ["", "该类没有可展示的轨迹。"]
    lines = ["",f'任务 `{x["task_id"]}`，来源 `{x["source"]}`，该类共 {x["n"]} 例。']
    for g,entry in x["groups"].items():
        status = entry["fault"] or FAIL[entry["outcome"]]
        actions = " → ".join(f'第{ev["turn"]}轮 '+a._event_text(ev) for ev in entry["trace"])
        lines.extend(["", f'- {g} {status}。{actions or "没有已记录的助手轮次"}。'])
    return lines


def _case_section(cases):
    text = ["## 测试集故障和失败案例", "",
            "在五组共同有效题中，对每类取师生合计轮数距该类中位数最近的一题，并列按任务 ID 排序。"
            "环境故障按本组独立选择，所有故障另见排除表。案例只用于解释现象。"
            "C、E 编号分别标记单条轨迹内的代码和错误，跨模型不可比较。"
            "执行成功仅表示 Python 返回零。输出匹配指已送入后续轮的单行输出与同题任一组已判对短答案一致，"
            "只在评测完毕后按完整值比较，不能证明模型已知道答案。"]
    for k,x in cases["contrasts"]["A2"].items():
        text.extend(["",f'### A2 与 T0，{KINDS[k]}']+_example_text(x))
    text.extend(["", "### 环境故障样本"])
    for g,x in cases["environment"].items():
        if x:
            text.extend(_example_text(x))
    if not any(cases["environment"].values()):
        text.extend(["","五组测试均无环境故障。"])
    text.extend(["","cases.json 另含 T0 与 B0、B1、A1 的逐类案例和匿名轮次。"
                 "未知根因只记录故障阶段和异常类型。未返回状态码的执行中断与正常 Python 非零返回分开统计。"])
    return text

def _rounds(z, five):
    p = z["paired"]
    delta = p["delta_pp"]
    direction = "无法估计" if delta is None else "持平" if not delta else ("下降" if delta<0 else "上升")+f" {abs(delta):.2f} 个百分点"
    ex = five["groups"]["A2"]["exhausted"]
    return ["## A2 的轮数耗尽有无改善","",
            f'R1 的 {score(z["r1"])} 和 R2 的 {score(z["r2"])} 均用本组有效分母。'
            "两轮故障题会变化，下面用两轮各四组均有效的固定交集。教师仅在 R2 参加，不影响这个交集。","",
            f'同题共 {p["n"]} 道、{p["clusters"]} 个来源簇。R1 耗尽 {frac(p["r1"],p["n"])}，'
            f'R2 耗尽 {frac(p["r2"],p["n"])}。样本耗尽率{direction}，'
            f'R2 减 R1 的配对 95% 区间为 {a._ci(p)} 个百分点。'
            f'其中 {p["relieved"]} 道不再耗尽，{p["new"]} 道新增耗尽，'
            f'{p["both"]} 道两轮均耗尽，{p["neither"]} 道均未耗尽。',"",
            f'R2 A2 自身有效轨迹中，{ex["n"]} 道耗尽题有 {ex["repeat_code"]} 道跨轮重复代码，'
            f'{ex["repeat_error"]} 道重复报错，{ex["frequent_short"]} 道高频短调用，'
            f'{ex["continued"]} 道在匹配同题判对的短答案后仍继续执行，{ex["no_answer"]} 道未作答。'
            "短调用指代码不超过 80 字符且最多两行非空行，高频要求至少四次并跨至少三个助手轮。"
            "五组匹配可使用教师判对值，四组原表只用学生判对值。现象可重叠，重复执行也可能用于验证。"
            "耗尽减少不保证答对更多，超长、提前停止和答错也会使轮数减少。"]


def _efficiency(result):
    params = result["parameters"]
    t = result["throughput"]
    lines = ["## 参数量与并发吞吐","",
             f'按实际加载的语言模型参数，教师 {params["teacher"]:,} 个，学生各 {params["student"]:,} 个。'
             f'教师为学生的 {params["compression_factor"]:.3f} 倍，学生较教师减少 {params["reduction_fraction"]:.2%}。'
             "不含额外训练状态，同一教师的两个副本只按一个模型算参数。", "",
             "学生采用单逻辑卡，教师使用双逻辑卡副本。表中任务包含故障。"
             "学生组从首题进度事件计至该组正式评测结束事件，包含末尾权重核验。"
             "教师从首条正式轨迹开始计至末条正式轨迹结束，含开发集调度等待。"
             "组间设备数、复制数和并发负载不同，观察到的处理速率不能解释为参数压缩导致的等倍加速。", "",
             "| 执行范围 | 位置 | 区间秒 | 位置/小时 |", "|---|---:|---:|---:|"]
    spans = list(t["groups"].items())
    spans.extend(("T0 "+TARGETS[k],v) for k,v in t["teacher_by_split"].items())
    spans.extend(("T0 副本 "+k,v) for k,v in t["replicas"].items())
    for g,w in spans+[("五组并行时间窗",t["overall"])]:
        if w is not None:
            lines.append(f'| {g} | {w["n"]} | {w["wall_s"]:.2f} | {w["episodes_per_hour"]:.2f} |')
    if t["overall"] is None:
        lines.extend(["","学生评测缺少完整起止时间证据，未估算五组总体吞吐量。"])
    else:
        lines.extend(["","T0 按分区、按副本分别拆解同一批位置。总体只计每个位置一次，分母取上述各组最早开始至最晚结束，"
                      "含中间加载和等待，重叠区间只计一次。该时间窗仅衡量正式评测阶段，完整预算另列。"])
    return lines


def _training(result):
    lines = ["## 训练量及解释限制",""]
    train = result.get("training")
    if train:
        lines.extend(["按各轨迹实际消费的监督位置累计，包含 R1 后续训沿用的部分。", "",
                      "| 模型 | 累计候选 | 有效训练轨迹 | 更新 | 监督 token | 每有效轨迹监督 token |",
                      "|---|---:|---:|---:|---:|---:|"])
        for g,s in train.items():
            lines.append(f'| {g} | {s["candidates"]} | {s["exposures"]} | {s["steps"]} | '
                         f'{s["loss_tokens"]:,} | {val(div(s["loss_tokens"],s["exposures"]))} |')
        lines.extend(["", "A2 与 A1 的累计监督 token 之比为 "
                      +val(div(train["A2"]["loss_tokens"],train["A1"]["loss_tokens"]))+"。"])
    else:
        lines.extend(["训练轨迹、更新数及有效监督量由独立的训练审计输出，本表未读取该汇总。"])
    lines.extend(["", "- 正式训练只用种子 42。重复使用原测试集，不能据此声称跨种子稳定或对全新任务普遍有效。",
                  "- A1 监督首轮，A2 监督所有助手轮，监督位置和 token 数不同。B1 只使用教师答对且成功执行过 Python 的示范，"
                  "可用轨迹因此减少。相同候选数不能保证更新数、算力、所访问的学生状态或监督总量相同。",
                  "- R2 修复并预载了部分沙盒依赖，环境差异可能影响跨轮结果。扩量也同时增加了优化步数，未分离各因素。",
                  "- 教师在训练候选中的 68.3% 属于历史示范统计。T0 成功率只计冻结教师本轮自主生成并由统一判分器评分的轨迹。",
                  "- 新来源诊断与原测试始终分开。四组原结果和诊断状态见 RESULTS.md，训练曲线及明细以训练审计为准。",
                  "- 原训练日志只有按监督 token 加权的每次更新平均损失。A2 的各轮 KL 已聚合，"
                  "仅凭每轮 token 数无法还原逐轮 KL 分布，此处未额外运行模型。"])
    return lines


def _report(result, cases):
    f = result["test"]["five"]
    pos = result["positions"]
    best = f["groups"]
    lines = ["# 冻结教师与四个学生的同题评测","",
             f'运行 `{result["run_id"]}`，训练锁定 {result["n"]} 道共同候选。'
             f'独立正式评测共 {pos} 个位置，含教师测试 {result["test"]["teacher_attempts"]} 个和开发 {result["dev"]["teacher_attempts"]} 个。'
             "未将训练示范、探针或新来源诊断任务纳入本表。", "",
             f'在五组共同有效的测试题上，T0 答对 {score(best["T0"]["common"])}，'
             f'B0 {score(best["B0"]["common"])}，B1 {score(best["B1"]["common"])}，'
             f'A1 {score(best["A1"]["common"])}，A2 {score(best["A2"]["common"])}。', "",
             a._comparison("原四组口径下 A2 相对 B1", result["test"]["four"]["pairs"]["A2-B1"]), "",
             a._comparison("五组同题下 A2 相对 T0",f["pairs"]["A2-T0"]), "",
             "## 口径与配对方法","",
             "- T0 为原始冻结 Qwen3.5-9B，B0 为原始 Qwen3.5-2B。B1 使用离线 SFT，A1 使用首轮 OPD，A2 使用全程 OPD。"
             "每个任务贪心一次、关闭 Thinking，各模型初始提示 token 已逐题对照。上限为十轮、九次 Python 执行、"
             "单次工具输出 2,000 字符和完整后缀 4,096 个 token。",
             "- 自身有效分母只排本组环境故障。四组交集用于保留原比较，五组交集用于教师对照。"
             "全量保守列按分派总数作分母，故障暂记未成功。模型失败只含环境有效而未答对的题，"
             "正常代码错误、无效作答及耗尽均保留。首次执行不择优重放。",
             f"- 各组差值均为左减右，改善与退化均按左侧判断。每个交集内部按任务 ID 排序，来源簇整体有放回重抽 {a.DRAWS:,} 次，"
             f"统计种子 {a.SEED}，各模型共用每次抽样，按抽中的题数加权，报 2.5% 与 97.5% 分位数。"
             "少于两个来源簇不估区间。区间只反映任务抽样波动，未校正多重比较。破折号表示不适用或缺少分母。"]
    for split,title in TARGETS.items():
        z = result[split]
        lines.extend(["",f"## {title}",""]+_summary_table(z))
        if split=="test":
            lines.extend([""]+_distill_table(z["five"]))
        lines.extend([""]+_behaviors(z.get("five") or z["four"]))
    lines.extend([""]+_rounds(result["a2_exhaustion"],f)+[""]+_case_section(cases["test"])+[""]+
                 _efficiency(result)+[""]+_training(result))
    lines.extend(["","## 证据位置","",
                  "原始记录保留在服务器。t0/analysis 下 results.json 含输入哈希、模型统计和输出校验值，"
                  "paired.json 含各交集和逐类 ID，details.jsonl 含分区、初次结果、行号及轨迹计数，"
                  "turns.jsonl 和 cases.json 保存匿名逐轮证据，timing_events.json 保留学生评测时间事件。"
                  "从项目根目录执行 `.runtime/bin/python -B r2/"+result["run_id"]+"/scripts/five.py` 可复算。"])
    return "\n".join(lines)+"\n"

def analyze(project,d):
    old = project/"runs"/"p3"/a.PARENT
    t = d/"t0"
    dest = t/"analysis"
    evidence = {"R1/plan.json":sha(old/"plan.json"), "R1/summary.json":sha(old/"summary.json")}
    def get(relative):
        path = d/relative
        evidence[relative] = sha(path)
        return read(path)
    check(evidence["R1/plan.json"]==a.PARENT_SHA,"R1 frozen plan")
    parent = read(old/"plan.json")
    manifest_path = project/"manifests/data_manifest.json"
    evidence["R1/data_manifest.json"] = sha(manifest_path)
    check(evidence["R1/data_manifest.json"]==parent["hashes"]["manifests/data_manifest.json"],"manifest digest")
    manifest = read(manifest_path)["tasks"]
    plan, lock, extra, done = map(get,("plan.json","final_lock.json","t0/plan.json","t0/done.json"))
    h, s = evidence["plan.json"], evidence["t0/plan.json"]
    check((d/"plan.sha256").read_text().strip()==h and (t/"plan.sha256").read_text().strip()==s,
          "frozen plan checksum")
    check(plan["parent_plan"]==a.PARENT_SHA and h==extra["parent_plan"]==lock["plan"]==done["plan"]
          and s==done["supplement"] and plan["run"]==extra["run"]==d.name and
          extra["deadline"]==plan["deadline"],"supplement ancestry")
    check(lock["n"] in (704,720) and done["group"]=="T0" and extra["frozen"] is True and
          extra["teacher_rev"]==plan["teacher_rev"] and extra["teacher_parameters"]==plan["teacher_frozen"],
          "final lock or teacher revision")
    check(extra["inputs"]==parent["eval_ids"]==plan["settings"]["eval_ids"],"frozen task sets")
    check(extra["limits"]==dict(seed=42,sample=False,thinking=False,max_turns=10,max_calls=9,tool_chars=2000,
                                whole_suffix=4096),"inference protocol")
    check(extra["statistics"]["seed"]==a.SEED and extra["statistics"]["draws"]==a.DRAWS and
          extra["statistics"]["paired"] is True,"comparison protocol")
    teacher_hash = parent["teacher_hash"]
    check(done["weight_hash"]==extra["teacher_hash"]==teacher_hash==plan["settings"]["teacher_hash"] and
          len(done["checks"])==2 and all(z["before"]==z["after"]==teacher_hash for z in done["checks"]),
          "teacher not frozen or wrong model")
    weights = dict(lock["hashes"],T0=teacher_hash)
    check(weights["B0"]==parent["student_hash"] and set(weights)==set(FIVE)
          and all(re.fullmatch("[a-f0-9]{64}",x) for x in weights.values()),"model hashes")
    check(done["test"]==a.SIZES["test"] and 0<=done["dev"]<=a.SIZES["dev"],"T0 coverage")
    student_n,teacher_n = plan["trainable"],plan["teacher_frozen"]
    check(0<student_n<teacher_n,"parameter count")
    result = dict(run_id=d.name,n=lock["n"],plan_sha256=h,supplement_sha256=s,teacher_hash=teacher_hash,
                  weights=weights,input_sha256=evidence,positions=0,
                  bootstrap=dict(seed=a.SEED,draws=a.DRAWS,paired=True,unit="source cluster",
                                 task_weighted=True,percentiles=[.025,.975]),
                  parameters=dict(student=student_n,teacher=teacher_n,compression_factor=teacher_n/student_n,
                                  reduction_fraction=1-student_n/teacher_n))
    if (d/"analysis/training.json").is_file():
        trained = get("analysis/training.json")
        check(trained["plan"]==h and trained["n"]==lock["n"] and trained["hashes"]==lock["hashes"],"training lock")
        result["training"] = {g:{k:trained["groups"][g]["cumulative"][k]
                                 for k in ("candidates","exposures","steps","loss_tokens")}
                              for g in ("B1","A1","A2")}
    r2 = get("results.json") if (d/"results.json").is_file() else None
    if r2:
        check(r2["plan_sha256"]==h and r2["n"]==lock["n"] and r2["weights"]==lock["hashes"],"R2 result lock")
    paired, cases, details, turns, panels, seen = {}, {}, [], [], {}, set()
    for split in TARGETS:
        ids = parent["eval_ids"][split]
        check(len(ids)==len(set(ids))==a.SIZES[split] and seen.isdisjoint(ids) and
              all(manifest[i]["split"]==split for i in ids),"assignment "+split)
        seen.update(ids)
        prompts = {}
        panel = {g:_load(d,g,split,ids,manifest,evidence,lock,s,weights[g],len(ids),prompts) for g in STUDENTS}
        if r2:
            for g in STUDENTS:
                name = f"{g}_{split}.jsonl"
                check(evidence["eval/"+name]==r2["input_sha256"]["R2/"+name],"student log changed")
        a._annotate(panel)
        four, ids4 = _cohort(panel,a.PAIRS)
        if r2:
            frozen = r2["R2"][split]
            check(all(four[k]==frozen[k] for k in ("pairs","exclusions","common_n")) and
                  all(four["groups"][g]["common"]==frozen["groups"][g]["common"] for g in STUDENTS),
                  "R2 four-way comparison drift")
        if split=="test":
            r1 = a._load_set(old,"test",ids,manifest,a.PARENT_SHA,evidence,original=read(old/"summary.json"))
            result["a2_exhaustion"], paired["a2_exhaustion"] = _turn_change(r1,panel)
        teacher = _load(d,"T0",split,ids,manifest,evidence,lock,s,teacher_hash,done[split],prompts)
        if teacher:
            name = f"T0_{split}.jsonl"
            check(evidence["t0/eval/"+name]==done["input_sha256"][name],"T0 evidence digest")
            check(set(x["replica"] for x in teacher.values()).issubset(set(done["probes"]["active"])),
                  "replica not authorized by probe")
        section = result[split] = dict(four=four,teacher_attempts=len(teacher),new_exclusions=[])
        tab = paired[split] = dict(four=ids4)
        ids5 = None
        if len(teacher)==len(ids):
            panel = dict(T0=teacher,**panel)
            # Matching is an explanatory post-hoc measure. Outcomes never change.
            a._annotate(panel)
            five, ids5 = _cohort(panel,a.PAIRS+EXTRA)
            check(set(ids5["common_ids"])<=set(ids4["common_ids"]),"intersection enlarged")
            section.update(five=five,new_exclusions=sorted(set(ids4["common_ids"])-set(ids5["common_ids"])))
            tab["five"] = ids5
            five["distribution"] = _distribution(panel,ids5)
            five["patterns"] = {k:len(v) for k,v in ids5["patterns"].items()}
            if split=="test":
                five["distillation"] = _distill(five)
            cases[split] = _examples(panel,ids5)
        elif teacher:
            # An incomplete optional development run contributes to accounting only.
            panel["T0"] = teacher
        panels[split] = panel
        start = len(details)
        a._public_rows(panel,"R2",split,details,turns)
        for r in details[start:]:
            i = r["task_id"]
            r.update(four_common=i in ids4["common_ids"] if r["group"] in STUDENTS else None,
                     five_common=i in ids5["common_ids"] if ids5 else None,weight_hash=weights[r["group"]])
        result["positions"] += len(details)-start
    check(result["positions"]==4*sum(a.SIZES.values())+done["test"]+done["dev"],"formal position count")
    result["throughput"],events = _throughput(d,panels,evidence)
    test_wall = result["throughput"]["teacher_by_split"]["test"]["wall_s"]
    if "test_wall_s" in done:
        check(math.isclose(test_wall,done["test_wall_s"],abs_tol=1e-4),"T0 test timing mismatch")
    result["throughput"]["test_teacher_wall_s"] = test_wall
    outputs = {"details.jsonl":"".join(map(a._dump,details)), "turns.jsonl":"".join(map(a._dump,turns)),
               "paired.json":a._dump(paired,True),"cases.json":a._dump(cases,True),
               "timing_events.json":a._dump(events)}
    report = _report(result,cases)
    dest.mkdir(parents=True,exist_ok=True)
    (d/"reports").mkdir(exist_ok=True)
    for name, content in outputs.items():
        a._write(dest/name,content)
    report_path = d/"reports/FIVE_MODELS.md"
    a._write(report_path,report)
    result["output_sha256"] = {"t0/analysis/"+name:sha(dest/name) for name in outputs}
    result["output_sha256"]["reports/FIVE_MODELS.md"] = sha(report_path)
    a._write(dest/"results.json",a._dump(result,True))
    return result


if __name__=="__main__":
    x = analyze(Path.cwd(),D)
    print("Verified formal positions",x["positions"],"common four",x["test"]["four"]["common_n"],
          "common five",x["test"]["five"]["common_n"],"n",x["n"])
