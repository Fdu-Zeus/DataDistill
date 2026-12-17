"""Read-only evaluation audit of R1 and R2. Standard library only.

Run from the original project directory. No sampler, grader, task files, remote
services or training state are touched. Output is limited to the R2 directory.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import re
import statistics
import unicodedata

D = Path(__file__).resolve().parents[1]
PARENT = "p3_1797356122"
PARENT_SHA = "ec61cc3b6e9a2251b6e4e65e023a72aef267b3a78f554798b705c7b8c36010ef"
GROUPS = ("B0", "B1", "A1", "A2")
PAIRS = (("A2","B1"), ("A2","A1"), ("A2","B0"), ("A1","B1"), ("A1","B0"), ("B1","B0"))
TITLES = {"test": "原测试集复测", "dev": "开发集", "diagnostic": "预留来源诊断"}
SIZES = {"dev": 38, "test": 85}
SEED, DRAWS = 42, 5000
TURN_CAP, EXEC_CAP, TOKEN_CAP = 10, 9, 4096
KNOWN_ERRORS = set(("AssertionError AttributeError FileNotFoundError ImportError IndexError KeyError "
                    "LookupError MemoryError ModuleNotFoundError NameError OSError OverflowError "
                    "ParserError PermissionError RuntimeError SyntaxError TypeError UnicodeDecodeError "
                    "ValueError ZeroDivisionError IndentationError UnboundLocalError TimeoutError "
                    "NotImplementedError RecursionError SystemExit "
                    "EmptyDataError JSONDecodeError BrokenPipeError").split())


def check(ok, why):
    if not ok:
        raise ValueError("R2 audit: " + why)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def ratio(x, n):
    return x / n if n else None


def pct(x):
    return f"{x:.1%}" if x is not None else "—"


def val(x):
    return f"{x:.2f}" if x is not None else "—"


def frac(x, n):
    return f"{x}/{n} ({pct(ratio(x,n))})" if n else "—（分母为 0）"


def score(x):
    return frac(x["ok"], x["n"])


def _count(x, n):
    return dict(ok=x, n=n, rate=ratio(x, n))


def _label(raw):
    # Never put traceback text, arbitrary names or OS error messages in artifacts.
    s = raw["stats"]
    if not s["env_failure"]:
        return None
    err = s.get("error_type", "")
    if err.startswith("grader_"):
        phase = "判分"
    elif not s["turns"]:
        phase = "沙盒启动"
    elif any("seconds" in c and "rc" not in c for t in raw["trace"] for c in t["calls"]):
        phase = "执行未返回状态码"
    else:
        phase = "沙盒会话其他阶段"
    key = err.removeprefix("grader_")
    kind = "超时" if s["timeout"] else (key if key in KNOWN_ERRORS else "未细分故障")
    return phase + "/" + kind


def _scalar(value):
    """In-memory key only. Compare full short single-line values, never substrings."""
    if not isinstance(value, str):
        return None
    text = unicodedata.normalize("NFKC", value.strip())
    if not text or len(text) > 256 or len(text.splitlines()) != 1 or text.startswith("(no output,"):
        return None
    return " ".join(text.split())


def _execution_detail(row):
    """Summarize actual Python results, assigning local anonymous code/error IDs.

    A second execution in the same assistant message cannot be a response
    to that message's errors. Compare against prior turns only.
    """
    codes, errors, previously_run, previous_errors = {}, {}, set(), set()
    details, outputs = [], {}
    good_after_error = False
    for event in row["trace"]:
        t = event["turn"]
        calls = []
        this_code, this_error = set(), set()
        for call in event["calls"]:
            if call.get("skipped"):
                calls.append({"kind": "skipped"})
            elif call.get("invalid"):
                calls.append({"kind": "invalid"})
            elif call["name"] == "submit_answer":
                calls.append({"kind": "submit"})
            elif "rc" not in call:
                check(row["stats"]["env_failure"], "missing call outcome")
                calls.append({"kind": "interrupted"})
            else:
                check(call["name"] == "run_python", "unexpected executable tool")
                code = call["argument"].replace("\r\n", "\n").strip()
                code_id = codes.setdefault(code, len(codes) + 1)
                this_code.add(code_id)
                ok = call["rc"] == 0
                out = call["output"].strip()
                short = len(code) <= 80 and sum(bool(line.strip()) for line in code.splitlines()) <= 2
                c = dict(kind="python", code_id=code_id, code_chars=len(code), short=short,
                         ok=ok, repeated_code=code_id in previously_run, repeated_error=False)
                if not ok:
                    signature = " ".join(out.splitlines()[-1].split()) if out else ""
                    if signature:
                        e = errors.setdefault(signature, len(errors) + 1)
                        this_error.add(e)
                        c.update(error_id=e, repeated_error=e in previous_errors)
                    name = signature.partition(":")[0]
                    c["error_class"] = name if name in KNOWN_ERRORS else "OtherError"
                else:
                    if any(d["errors"] for d in details):
                        good_after_error = True
                    key = _scalar(out)
                    if key and event.get("context_end", 0) > event["end"]:
                        outputs.setdefault(key, set()).add(t)
                calls.append(c)
        previously_run.update(this_code)
        previous_errors.update(this_error)
        py = [c for c in calls if c["kind"] == "python"]
        details.append(dict(turn=t, generated=event["end"]-event["start"],
                            observation=event.get("context_end",event["end"])-event["end"],
                            dropped_observation=event.get("dropped_observation_tokens", 0),
                            calls=calls, executed=len(py), errors=sum(not c["ok"] for c in py)))
    return details, outputs, good_after_error


def _episode(raw, digest, line):
    s, trace = raw["stats"], raw["trace"]
    check(type(raw["success"]) is bool and type(s["env_failure"]) is bool and
          not (s["env_failure"] and raw["success"]), "grading state")
    check(raw["grade_method"] != "not_scored" and (not s["timeout"] or s["env_failure"]), "ungraded or timeout")
    check((raw["grade_method"]=="environment_failure") == s["env_failure"], "grader and fault conflict")
    grade = raw["grade_method"]
    if grade not in {"environment_failure","exact","invalid","miss","math_verify","numeric","numeric_scaled"}:
        grade = "other"
    check(s["sample"] is False and s["seed"] == 42, "decoding changed")
    check(0 <= s["turns"] == len(trace) <= TURN_CAP and 0 <= s["python_calls"] <= EXEC_CAP,
          "turn or execution budget")
    check(s["turn_limit"] == (s["stop_reason"] == "turn_limit") and
          s["token_limit"] == (s["stop_reason"] == "token_limit"), "stop reason mismatch")
    check(s["stop_reason"] in {"turn_limit","token_limit","invalid","text","submit_answer",
                                "early_stop","env_failure"}, "unknown stop reason")
    suffix = s["generated_tokens"] + s["observation_tokens"]
    check(0 <= suffix <= TOKEN_CAP and (not s["turn_limit"] or s["turns"] == TURN_CAP),
          "suffix or turn count")
    check(len(raw["roles"]) == len(raw["input_ids"]) == s["prompt_tokens"] + suffix,
          "token provenance length")
    cursor = s["prompt_tokens"]
    for n, event in enumerate(trace, 1):
        end = event["end"]
        check(event["turn"] == n and event["start"] == cursor < end <= len(raw["roles"]) and
              raw["roles"][cursor:end] == [n] * (end - cursor), "generation boundary")
        if event["eos"] is not None:
            check(raw["input_ids"][end-1] == event["eos"] in (248044,248046), "EOS mismatch")
        cursor = event.get("context_end", end)
        check(end <= cursor <= len(raw["roles"]) and not any(raw["roles"][end:cursor]), "context boundary")
    check(cursor == len(raw["roles"]) and not any(raw["roles"][:s["prompt_tokens"]]) and
          sum(v > 0 for v in raw["roles"]) == s["generated_tokens"], "prompt mask or suffix mismatch")
    check(s["input_tokens"] == sum(ev["start"] for ev in trace) and
          s["total_tokens"] == s["input_tokens"] + s["generated_tokens"], "inference token accounting")
    turns, outputs, corrected = _execution_detail(raw)
    py = [c for ev in turns for c in ev["calls"] if c["kind"] == "python"]
    short = sum(c["short"] for c in py)
    nshortturns = sum(any(c.get("short") for c in ev["calls"]) for ev in turns)
    if not s["env_failure"]:
        check(len(py) == s["python_calls"] and sum(not c["ok"] for c in py) == s["python_errors"],
              "tool return codes")
        check(s["recovery_eligible"] == (s["python_errors"] > 0) and s["corrected"] == corrected,
              "recovery status")
    answer_key = _scalar(raw.get("answer")) if raw["success"] and s["answered"] else None
    # Only selected, validated counters are released. Intermediate values with an
    # underscore are discarded before serializing the record.
    fields = ("turns", "tool_calls", "invalid_tool_calls", "submitted", "answered", "turn_limit",
              "token_limit", "env_failure", "timeout", "stop_reason", "generated_tokens", "input_tokens",
              "total_tokens", "prompt_tokens", "observation_tokens", "wall_seconds", "cpu_seconds",
              "generation_seconds", "tool_seconds")
    return dict(task_id=raw["task_id"], source=raw["source"], cluster=raw["cluster"],
                line=line, row_sha256=digest, success=raw["success"], fault=_label(raw), grade_method=grade,
                invalid_output=not s["env_failure"] and (s["invalid_output"] or raw["grade_method"]=="invalid"),
                **{k:s[k] for k in fields}, python_calls=len(py), python_errors=sum(not c["ok"] for c in py),
                corrected=corrected, recovered=corrected and raw["success"], suffix=suffix,
                turn_boundary=s["turns"] == TURN_CAP, token_boundary=suffix == TOKEN_CAP,
                repeat_code_calls=sum(c["repeated_code"] for c in py),
                repeat_error_calls=sum(c["repeated_error"] for c in py),
                short_calls=short, short_turns=nshortturns, frequent_short=short>=4 and nshortturns>=3,
                single_value_seen=False, matched_self=False, matched_peer=False, extra_after_match=0,
                _answer=answer_key, _outputs=outputs, _trace=turns)


def _annotate(data):
    """Compute post-hoc value matches after all outcomes are frozen, within one split."""
    for i in sorted(data["B0"]):
        approved = {g:v[i]["_answer"] for g,v in data.items() if v[i]["_answer"]}
        for g, rows in data.items():
            r = rows[i]
            seen = set()
            for who, answer in approved.items():
                matches = r["_outputs"].get(answer, ())
                if matches:
                    seen.update(matches)
                    r["matched_self" if who == g else "matched_peer"] = True
            r["single_value_seen"] = bool(seen)
            for event in r["_trace"]:
                event["value_match"] = event["turn"] in seen
            if seen:
                r["first_match_turn"] = min(seen)
                r["extra_after_match"] = sum(e["executed"] for e in r["_trace"] if e["turn"] > min(seen))


def _behavior(rows):
    n = len(rows)
    add = lambda key: sum(r[key] for r in rows)
    count = lambda key: sum(bool(r[key]) for r in rows)
    turns = [r["turns"] for r in rows]
    return dict(n=n, mean_turns=ratio(sum(turns),n), median_turns=statistics.median(turns) if turns else None,
                mean_generated=ratio(add("generated_tokens"),n), mean_total=ratio(add("total_tokens"),n),
                generated_tokens=add("generated_tokens"), tool_calls=add("tool_calls"),
                invalid_calls=add("invalid_tool_calls"), python_calls=add("python_calls"),
                python_errors=add("python_errors"), error_episodes=count("python_errors"),
                execution_error_rate=ratio(add("python_errors"),add("python_calls")),
                corrected=count("corrected"), recovered=count("recovered"),
                recovery_rate=ratio(count("recovered"),count("python_errors")),
                submitted=count("submitted"), answered=count("answered"), no_answer=n-count("answered"),
                no_submit=n-count("submitted"), invalid=count("invalid_output"),
                turn_limit=count("turn_limit"), token_limit=count("token_limit"),
                turn_rate=ratio(count("turn_limit"),n), token_rate=ratio(count("token_limit"),n),
                both_limit_flags=sum(r["turn_limit"] and r["token_limit"] for r in rows),
                reached_last=count("turn_boundary"), reached_cap=count("token_boundary"),
                reached_both=sum(r["turn_boundary"] and r["token_boundary"] for r in rows),
                repeat_code=count("repeat_code_calls"), repeat_error=count("repeat_error_calls"),
                repeat_code_calls=add("repeat_code_calls"), repeat_error_calls=add("repeat_error_calls"),
                short_calls=add("short_calls"), frequent_short=count("frequent_short"),
                value_match=count("single_value_seen"), continued=count("extra_after_match"),
                self_match=count("matched_self"), peer_match=count("matched_peer"),
                continued_calls=add("extra_after_match"), stops=dict(Counter(r["stop_reason"] for r in rows)),
                error_sources=dict(Counter(r["source"] for r in rows if r["python_errors"])))


def _group(rows, common):
    assigned = list(rows.values())
    valid = [r for r in assigned if not r["env_failure"]]
    selected = [rows[i] for i in sorted(common)]
    exhausted = [r for r in valid if r["turn_limit"]]
    ok = sum(r["success"] for r in valid)
    cost = {}
    for key in ("wall_seconds","cpu_seconds","generation_seconds","tool_seconds","generated_tokens",
                "input_tokens","total_tokens","observation_tokens"):
        vals = [r[key] for r in assigned if r[key] is not None]
        cost[key] = dict(n=len(vals), total=sum(vals) if vals else None)
    return dict(common=_count(sum(r["success"] for r in selected),len(selected)),
                valid=_count(ok,len(valid)), conservative=_count(ok,len(assigned)),
                faults=len(assigned)-len(valid), timeouts=sum(r["timeout"] for r in assigned),
                behavior=_behavior(valid), common_behavior=_behavior(selected), exhausted=_behavior(exhausted),
                cost=cost)


def _quantile(sorted_values, p):
    k = (len(sorted_values)-1)*p
    lo = math.floor(k)
    return sorted_values[lo] + (k-lo)*(sorted_values[math.ceil(k)]-sorted_values[lo])


def _paired(data, common, comparisons):
    """Resample intact clusters once per draw for every requested contrast.

    Preserve R1 cluster ordering (first appearance among sorted task IDs).
    Rates are task weighted, with a freshly computed denominator for every draw.
    """
    ordered = sorted(common)
    ref = next(iter(data.values()))
    buckets = defaultdict(list)
    for i in ordered:
        buckets[ref[i]["cluster"]].append(i)
    counts, detail, vectors = {}, {}, {}
    for target, other in comparisons:
        key = target + "-" + other
        bins = {k:[] for k in ("improved","regressed","both_success","both_fail")}
        effects = {}
        for i in ordered:
            a, b = data[target][i]["success"], data[other][i]["success"]
            kind = ("both_success" if a else "both_fail") if a == b else ("improved" if a else "regressed")
            bins[kind].append(i)
            effects[i] = int(a)-int(b)
        net = sum(effects.values())
        detail[key] = bins
        vectors[key] = [sum(effects[i] for i in block) for block in buckets.values()]
        counts[key] = dict(**{k:len(v) for k,v in bins.items()}, net=net, n=len(ordered),
                           unchanged=len(bins["both_fail"])+len(bins["both_success"]),
                           delta_pp=ratio(100*net,len(ordered)), ci95_pp=None, clusters=len(buckets))
    k = len(buckets)
    if k >= 2:
        rng = random.Random(SEED)
        sizes = [len(v) for v in buckets.values()]
        dist = {name:[] for name in vectors}
        for _ in range(DRAWS):
            draw = rng.choices(range(k), k=k)
            n = sum(sizes[j] for j in draw)
            for name, v in vectors.items():
                dist[name].append(100*sum(v[j] for j in draw)/n)
        for name, array in dist.items():
            array.sort()
            counts[name]["ci95_pp"] = [_quantile(array, q) for q in (.025,.975)]
    return counts, detail


def cohort(data, cross=False):
    keys = list(data)
    ref = data[keys[0]]
    for label, rows in data.items():
        check(rows.keys() == ref.keys(), f"{label} incomplete assignment")
        check(all(rows[i]["cluster"] == ref[i]["cluster"] and rows[i]["source"] == ref[i]["source"]
                  for i in ref), f"{label} source changed")
    exclusions = {i:{k:rows[i]["fault"] for k,rows in data.items() if rows[i]["env_failure"]} for i in sorted(ref)}
    exclusions = {i:reason for i,reason in exclusions.items() if reason}
    common = set(ref) - exclusions.keys()
    pairs = [("R2_"+g,"R1_"+g) for g in GROUPS] if cross else PAIRS
    comp, paired = _paired(data,common,pairs)
    groups = {g:_group(rows,common) for g,rows in data.items()}
    return (dict(assigned=len(ref), common_n=len(common), clusters=len({ref[i]["cluster"] for i in common}),
                 groups=groups, pairs=comp, exclusions=exclusions),
            dict(common_ids=sorted(common), excluded=exclusions, pairs=paired))


def _load(path, group, expected_ids, manifest, plan, weight, hashes, alias, *, replay=False):
    rows = {}
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for no, line in enumerate(f,1):
            digest.update(line)
            row = json.loads(line)
            i = row["task_id"]
            check(i in expected_ids and i not in rows, f"{alias}:{no}: duplicate or unexpected ID")
            check(row["plan"] == plan and row["group"] == group, f"{alias}:{no}: plan or group mismatch")
            if weight is not None:
                check(row["weight_hash"] == weight, f"{alias}:{no}: weight mismatch")
            check(all(row[k] == manifest[i][k] for k in ("source","cluster")), f"{alias}:{no}: manifest")
            rows[i] = _episode(row,hashlib.sha256(line).hexdigest(),no)
    if not replay:
        check(set(rows) == set(expected_ids), f"{alias}: incomplete group")
    hashes[alias] = digest.hexdigest()
    return rows


def _load_set(folder, split, ids, manifest, ref, hashes, current=None, original=None):
    data = {}
    for g in GROUPS:
        name = f"{g}_{split}.jsonl"
        alias = ("R2/" if current else "R1/") + name
        data[g] = _load(folder/name,g,ids,manifest,ref,current[g] if current else None,hashes,alias)
        if original is not None:
            check(original["input_sha256"][name] == hashes[alias], f"R1 input digest {name}")
    _annotate(data)
    return data


def _sensitivity(folder, split, data, manifest, ref, weights, hashes):
    replacements = {}
    for g in GROUPS:
        file = folder / f"{g}_{split}_replay.jsonl"
        if not file.is_file():
            continue
        eligible = {i for i,r in data[g].items() if r["env_failure"]}
        redo = _load(file,g,eligible,manifest,ref,weights[g],hashes,"R2/"+file.name,replay=True)
        for i, r in redo.items():
            replacements[g,i] = r
    if not replacements:
        return None
    # Recompute peer matches on a separate copy. Never mutate the primary outcome.
    import copy
    updated = copy.deepcopy(data)
    for (g,i),r in replacements.items():
        updated[g][i] = r
    for rows in updated.values():
        for r in rows.values():
            r.update(matched_self=False,matched_peer=False,single_value_seen=False,extra_after_match=0)
            r.pop("first_match_turn",None)
    _annotate(updated)
    stats, paired = cohort(updated)
    stats["replays"] = [dict(group=g,task_id=i,original=data[g][i]["fault"],remaining=r["fault"],
                             success=r["success"],line=r["line"],row_sha256=r["row_sha256"])
                        for (g,i),r in sorted(replacements.items())]
    return stats,paired,replacements


def _diagnostic(d, parent_plan, manifest, hashes, ref, weights):
    path = d/"manifests/diagnostic.json"
    if not path.is_file() or not read(path):
        return None, "没有冻结的合格新来源任务，未纳入诊断。"
    if not (d/"diag_lock.json").is_file():
        return None, "未锁定额外评测档位，未纳入诊断。"
    lock = read(d/"diag_lock.json")
    n = lock["n"]
    if not n:
        return None, "诊断档位为零，未进行额外评测。"
    selected = read(path)[:n]
    selected = [x["task_id"] if isinstance(x,dict) else x for x in selected]
    if n not in (16,32,64) or len(set(selected)) != n:
        return None, "诊断档位或清单不完整，保留原记录并排除该档。"
    for g in GROUPS:
        f = d/"eval"/f"{g}_diagnostic.jsonl"
        if not f.is_file():
            return None, "四组诊断未全部落盘，整档排除。"
        with f.open("rb") as stream:
            if sum(1 for _ in stream) != n:
                return None, "诊断日志未完整覆盖锁定档位，整档排除。"
    try:
        candidates = read(d/"manifests/candidates.json")
        if isinstance(candidates, dict):
            candidates = candidates.get("ids", candidates.get("candidates", []))
        check(candidates, "missing candidate list")
        candidates = [x["task_id"] if isinstance(x,dict) else x for x in candidates]
        protected = (set(candidates) | set(parent_plan["ids"]) | set(parent_plan["smoke_excluded"])
                     | set(parent_plan["eval_ids"]["dev"]) | set(parent_plan["eval_ids"]["test"]))
        clusters = {manifest[i]["cluster"] for i in protected}
        check(all(manifest[i]["cluster"] not in clusters and manifest[i]["split"]=="train" for i in selected)
              and len({manifest[i]["cluster"] for i in selected}) == n, "diagnostic overlap")
        panel = _load_set(d/"eval","diagnostic",selected,manifest,ref,hashes,current=weights)
    except (KeyError,ValueError,TypeError):
        return None, "诊断清单、来源簇或日志一致性核验失败，整档排除。"
    return panel, f"锁定并完成每组 {n} 题，每簇一题。题目来自预留的新来源训练分区，按原 grader 评分。标签未经 verified 同级复核，静态筛选可能偏向简单题，仅作补充。"


def _public_rows(data, label, split, details, turns):
    for g,rows in data.items():
        for i,r in sorted(rows.items()):
            head = dict(round=label,split=split,group=g,task_id=i)
            details.append({**head, **{k:v for k,v in r.items() if not k.startswith("_")}})
            turns.extend({**head, **e} for e in r["_trace"])


def _write(path, content):
    temp = path.with_suffix(path.suffix+".partial")
    temp.write_text(content,encoding="utf-8")
    temp.replace(path)


def _dump(obj, pretty=False):
    return json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2 if pretty else None,
                      separators=None if pretty else (",", ":"))+"\n"


def _ci(p):
    interval = p["ci95_pp"]
    return "—" if interval is None else f"[{interval[0]:+.2f}, {interval[1]:+.2f}]"


def _pairs_table(stats):
    lines = ["", "| 目标减对照 | 同成 | 同败 | 改善 | 退化 | 净胜 | 差值（百分点） | 95% 区间（百分点） |",
             "|---|---:|---:|---:|---:|---:|---:|---|"]
    for key, p in stats["pairs"].items():
        delta = "—" if p["delta_pp"] is None else f'{p["delta_pp"]:+.2f}'
        lines.append(f'| {key} | {p["both_success"]} | {p["both_fail"]} | {p["improved"]} | '
                     f'{p["regressed"]} | {p["net"]:+d} | {delta} | {_ci(p)} |')
    return lines


def _score_table(stats):
    lines = ["",f'分派 {stats["assigned"]} 题，四组共同有效 {stats["common_n"]} 题，'
             f'覆盖 {stats["clusters"]} 个来源簇。', "",
             "| 组别 | 共同有效成功率 | 本组有效成功率 | 全量保守成功率 | 故障 | 其中超时 | 无效输出 |",
             "|---|---|---|---|---:|---:|---:|"]
    for g,x in stats["groups"].items():
        lines.append(f'| {g} | {score(x["common"])} | {score(x["valid"])} | {score(x["conservative"])} | '
                     f'{x["faults"]} | {x["timeouts"]} | {x["behavior"]["invalid"]} |')
    return lines


def _exclusions(stats):
    if not stats["exclusions"]:
        return ["", "没有环境故障排除项。"]
    lines = ["", "| 退出共同分母的任务 ID | 首次故障所在组与归类 |","|---|---|"]
    for i, failed in stats["exclusions"].items():
        lines.append(f'| `{i}` | ' + "、".join(f"{g} {reason}" for g,reason in failed.items()) + " |")
    return lines


def _cross_table(stats):
    lines = ["",f'两轮八份日志共同有效 {stats["common_n"]}/{stats["assigned"]} 题，涉及 {stats["clusters"]} 个来源簇。'
             "差值、改善和退化均在这同一组 ID 内计算。", "",
             "| 组别 | R1 | R2 | 改善 | 退化 | 不变（同成 / 同败） | 净胜 | 变化（百分点） | 95% 区间（百分点） |",
             "|---|---|---|---:|---:|---|---:|---:|---|"]
    for g in GROUPS:
        p = stats["pairs"][f"R2_{g}-R1_{g}"]
        r1,r2 = (stats["groups"][f"R{j}_{g}"]["common"] for j in (1,2))
        lines.append(f'| {g} | {score(r1)} | {score(r2)} | {p["improved"]} | {p["regressed"]} | '
                     f'{p["unchanged"]}（{p["both_success"]} / {p["both_fail"]}） | {p["net"]:+d} | '
                     f'{val(p["delta_pp"])} | {_ci(p)} |')
    return lines


def _behaviors(stats):
    lines = ["", "| 组别 | 轮数均值 / 中位数 | 题均生成 token | 题均含重复输入 token | 无效请求/请求 | 出错执行/全部执行 | 错后执行成功/有错题 | 最终恢复/有错题 |",
             "|---|---:|---:|---:|---:|---|---|---|"]
    for g,x in stats["groups"].items():
        b = x["behavior"]
        lines.append(f'| {g} | {val(b["mean_turns"])} / {val(b["median_turns"])} | {val(b["mean_generated"])} | '
                     f'{val(b["mean_total"])} | {b["invalid_calls"]}/{b["tool_calls"]} | '
                     f'{frac(b["python_errors"],b["python_calls"])} | {frac(b["corrected"],b["error_episodes"])} | '
                     f'{frac(b["recovered"],b["error_episodes"])} |')
    lines.extend(["","| 组别 | 显式提交 | 含文本作答 | 后缀耗尽 | 轮次耗尽 | 同时触及两条数值边界 |",
                  "|---|---|---|---|---|---|"])
    for g,x in stats["groups"].items():
        b = x["behavior"]
        lines.append("| "+g+" | "+" | ".join(frac(b[k],b["n"]) for k in
                     ("submitted","answered","token_limit","turn_limit","reached_both"))+" |")
    lines.extend(["", "| 组别 | 全部分派生成 token | 含重复预填 token | 逐题秒数之和 | 沙盒 CPU 秒（有记录题数） |",
                  "|---|---:|---:|---:|---:|"])
    for g,x in stats["groups"].items():
        c = x["cost"]
        lines.append(f'| {g} | {c["generated_tokens"]["total"]:,} | {c["total_tokens"]["total"]:,} | '
                     f'{val(c["wall_seconds"]["total"])} | {val(c["cpu_seconds"]["total"])}（{c["cpu_seconds"]["n"]}） |')
    return lines


def _comparison(key, contrast):
    if contrast["delta_pp"] is None:
        return f"{key} 无共同有效样本。"
    d = contrast["delta_pp"]
    ci = contrast["ci95_pp"]
    note = ("簇数不足" if ci is None else "区间覆盖零" if ci[0] <= 0 <= ci[1] else "区间未覆盖零")
    word = ("持平" if not d else f"{'领先' if d > 0 else '落后'} {abs(d):.2f} 个百分点")
    return (f'{key} {word}，改善 {contrast["improved"]} 题，退化 {contrast["regressed"]} 题。'
            f'95% 区间为 {_ci(contrast)} 个百分点，{note}。')


def results_md(results):
    main = results["R2"]["test"]
    first = results["R1"]["test"]
    cross = results["cross_round"]["test"]
    b = first["groups"]["A2"]["behavior"]
    doc = ["# R2 扩量实验与配对复测", "",
           f'运行 `{results["run_id"]}`，共同候选 {results["n"]} 题。原测试集已经用于 R1，'
           f'本轮在 {main["common_n"]} 道共同有效题上，A2 答对 {score(main["groups"]["A2"]["common"])}。', "",
           *[_comparison("A2 相对 "+g,main["pairs"]["A2-"+g]) for g in ("B1","A1","B0")], "",
           _comparison("A2 在两轮共同有效题上相对 R1",cross["pairs"]["R2_A2-R1_A2"]), "",
           "各组初次贪心评测一次，开发集单列。相同测试题的复测不提供一套全新的独立测试样本。"
           "B0 使用相同的原始学生，它在两轮间的变化用于检查运行环境与解码波动。", "",
           "## 分母与区间", "",
           "- 四组共同分母只保留该轮所有组均无环境故障的任务。本组分母只排除自身环境故障。"
           "全量保守结果按首次分派计算，初次故障暂计未成功。允许的基础设施重放只进入敏感性分析。",
           "- 无效输出、Python 非零返回、达到长度或轮数限制均保留在正常评测分母。"
           "故障原因来自日志类型，无法仅凭通用异常名进一步定位根因。",
           f"- 同轮组间比较和跨轮比较分别在各自共同有效集按任务 ID 升序整理。以来源簇为单元有放回抽样 {DRAWS:,} 次，"
           f"统计种子 {SEED}。同一抽样同步应用于各组，将抽中簇全部题目带入，按题数重新计算成功率差。"
           "报告 2.5% 和 97.5% 分位数。少于两簇不报告区间。破折号表示无分母或不可估计。",
           "- 训练种子只有 42。区间反映来源簇抽样波动，未覆盖训练随机性，也未校正多重比较。"
           "扩量同时增加可用于更新的数据和优化步数，监督位置与监督量也未分离。结果仅比较整套配置。",
           "- 行为统计使用本组有效题。错误率按实际 Python 执行计。报错后另一个助手轮有正常执行且最终答对才计恢复。"
           "终止原因互斥，轮数耗尽和长度耗尽按首次记录的 stop_reason 计。"
           "达到第 10 轮并使用满 4096 个后缀 token 可同时触及两条数值边界，单列且不重复加总。"
           "观察插入不下时也可能提前触发长度耗尽。逐题时间之和不等于作业墙钟。", "",
           "## R1 摘要核对", "",
           f'按 R1 原日志，A2 轮次耗尽为 {frac(b["turn_limit"],b["n"])}，分母来自本组有效题。'
           f'四组共同有效分母为 {first["common_n"]}。'
           + ("与用户提供的 R1 五项摘要一致。" if not results["r1_differences"] else
              "与用户提供的摘要有差异，以下采用逐题原始记录。")]
    doc.extend(results["r1_differences"])
    for split in ("test","dev"):
        doc.extend(["",f"## {TITLES[split]}","", "### R2 首次结果"])
        panel = results["R2"][split]
        doc.extend(_score_table(panel)+_exclusions(panel)+_pairs_table(panel)+_behaviors(panel))
        doc.extend(["", "### R1 原记录复核"])
        old = results["R1"][split]
        doc.extend(_score_table(old)+_exclusions(old)+_pairs_table(old)+_behaviors(old))
        doc.extend(["", "### R2 相对 R1 的同题变化"])
        doc.extend(_cross_table(results["cross_round"][split]))
        doc.extend(["","### 基础设施重放敏感性"])
        replay = results["sensitivity"].get(split)
        if replay:
            doc.extend(["", "各故障位置最多一次重放，直接代换首次故障，不按成绩选优。"])
            doc.extend(_score_table(replay)+_pairs_table(replay))
            for r in replay["replays"]:
                outcome = r["remaining"] or ("答对" if r["success"] else "未答对")
                doc.append(f'- {r["group"]} `{r["task_id"]}` 从 {r["original"]} 变为 {outcome}。')
        else:
            doc.extend(["", "没有单独重放记录，保留原始口径。"])
    doc.extend(["", "## 预留来源诊断", "", results["diagnostic_status"]])
    if "diagnostic" in results["R2"]:
        panel = results["R2"]["diagnostic"]
        doc.extend(["", "独立列示，不并入原测试分数。"])
        doc.extend(_score_table(panel)+_exclusions(panel)+_pairs_table(panel)+_behaviors(panel))
        doc.extend(["", "来源清单按任务 ID 对应 eval_details.jsonl 的 source 与 cluster 字段。"])
    doc.extend(["", "## 复核路径", "",
                "results.json 含分组统计和证据哈希，paired.json 含各类别任务 ID 与未配对原因。"
                "eval_details.jsonl 记录逐题分母、行为计数及原始行号，trajectory_turns.jsonl 为匿名逐轮证据。"
                "训练规模、教师筛选、监督密度、更新和资源时间由同一冻结档位的训练审计另报。"])
    return "\n".join(doc)+"\n"


def _case_options(data, common):
    rows = data["A2"]
    choices = [
        ("耗尽轮次且重复执行同一段代码", lambda r:r["turn_limit"] and r["repeat_code_calls"]),
        ("耗尽轮次且重复收到同一报错", lambda r:r["turn_limit"] and r["repeat_error_calls"]),
        ("命中已判对值后仍执行且未作答", lambda r:r["extra_after_match"] and not r["answered"]),
        ("高频短调用且未作答", lambda r:r["frequent_short"] and not r["answered"]),
        ("耗尽轮次但未重复代码、未重复报错", lambda r:r["turn_limit"] and not r["repeat_code_calls"]
         and not r["repeat_error_calls"]),
        ("命中已判对值后下一轮直接提交成功", lambda r:r["single_value_seen"] and r["success"]
         and r["submitted"] and r["first_match_turn"]+1 == r["turns"] and not r["extra_after_match"]),
        ("重复调用后仍答对", lambda r:r["repeat_code_calls"] and r["success"]),
        ("高频短调用后仍答对", lambda r:r["frequent_short"] and r["success"]),
        ("报错后跨轮修正并答对", lambda r:r["recovered"]),
        ("相对 B1 改善", lambda r:r["success"] and not data["B1"][r["task_id"]]["success"]),
        ("相对 B1 退化", lambda r:not r["success"] and data["B1"][r["task_id"]]["success"]),
    ]
    by_id = {}
    categories = []
    for label, fn in choices:
        subset = [rows[i] for i in common if fn(rows[i])]
        chosen = None
        if subset:
            median = statistics.median(x["turns"] for x in subset)
            chosen = min(subset,key=lambda r:(abs(r["turns"]-median),r["task_id"]))["task_id"]
            by_id.setdefault(chosen,[]).append(label)
        categories.append(dict(label=label,n=len(subset),task_id=chosen))
    return by_id,categories


def _event_text(event):
    actions = []
    for c in event["calls"]:
        if c["kind"] == "python":
            word = f'C{c["code_id"]}·{c["code_chars"]}字'
            if c["repeated_code"]:
                word += "·重复"
            if c["ok"]:
                word += "·成功"
            else:
                word += "·"+c["error_class"]
                if c.get("error_id"):
                    word += f' E{c["error_id"]}'
                if c["repeated_error"]:
                    word += "·重复错误"
            actions.append(word)
        else:
            actions.append({"interrupted":"环境中断","submit":"提交答案","skipped":"未执行",
                            "invalid":"无效调用"}[c["kind"]])
    if event["value_match"]:
        actions.append("输出匹配判对值")
    if event["dropped_observation"]:
        actions.append("观察超长未插入")
    return "、".join(actions) or "没有完整工具请求"


def trajectory_md(results, test_data, chosen):
    r = results["R2"]["test"]["groups"]["A2"]
    b, ex = r["behavior"], r["exhausted"]
    lines = ["# 工具轨迹与终止原因", "",
             f'本轮 A2 的有效测试轨迹为 {b["n"]} 条，其中 {ex["n"]} 条因轮次耗尽结束。'
             f'这 {ex["n"]} 条里，{ex["repeat_code"]} 条重复执行过相同代码，'
             f'{ex["repeat_error"]} 条跨轮出现同一报错，{ex["frequent_short"]} 条多次执行短代码，'
             f'{ex["continued"]} 条曾输出同题已判对值并继续执行。'
             "这些行为可能同时出现，不能相加或直接解释为耗尽的原因。", "",
             "## 事先固定的观察规则", "",
             "- 重复执行要求在后续助手轮再次实际执行仅统一换行、去除首尾空白后相同的代码。"
             "重复报错指后续轮再次出现相同的非空错误输出末行，折叠空白。只比较先前轮次。"
             "重复代码可能引用已经变化的会话状态，重复错误末行也可能来自不同代码。",
             "- 短代码为最多 80 个字符且最多两行非空行。至少四次短执行并跨越至少三个助手轮计高频。"
             "无效、未执行和中断的请求不计入已执行的 Python 调用。",
             "- 结果匹配只比较已送入下一轮的成功执行单行输出，与同一轮实验、同一分区、同一任务内任一组经判对的提交或文本答案。"
             "完整值最长 256 字符，做 NFKC 规范化及空白折叠。仅统计更晚助手轮再次执行 Python 的情况。"
             "未读取标签或重复判分。若四组均未答对，此指标无法发现匹配。",
             "- 单行数值相同可能只是巧合，也可能有合理的再次验证需求。匹配只提示存在可以进一步审阅的行为，"
             "无法证明结果已经充分、模型知道答案或额外计算必然多余。",
             "- 失败、无显式提交和无作答含义不同。纯文本作答可以通过判分。"
             "表内行为计数以每组有效任务为分母，另列耗尽轮次子集。各组分母可能不同。", ""]
    for split in TITLES:
        if split not in results["R2"]:
            continue
        lines.extend([f"## {TITLES[split]}", "",
                      "| 轮次与组别 | 有效题 | 重复执行题 | 重复报错题 | 短调用/执行 | 高频短调用题 | 无显式提交 | 无作答 | 结果匹配题 | 匹配后继续题 |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for rnd in ("R1","R2"):
            if split not in results[rnd]:
                continue
            for g,x in results[rnd][split]["groups"].items():
                for label,key in ((g,"behavior"),(g+" 耗尽","exhausted")):
                    if key=="exhausted" and g!="A2":
                        continue
                    v = x[key]
                    lines.append(f'| {rnd} {label} | {v["n"]} | {v["repeat_code"]} | {v["repeat_error"]} | '
                                 f'{v["short_calls"]}/{v["python_calls"]} | {v["frequent_short"]} | '
                                 f'{v["no_submit"]} | {v["no_answer"]} | {v["value_match"]} | {v["continued"]} |')
        lines.append("")
    lines.extend(["## 本轮 A2 测试案例与相反表现", "",
                  "只在四组共同有效的测试 ID 上筛选。每类选取轮数离该类中位数最近的轨迹，平局按任务 ID 升序取首个。"
                  "同一任务可符合多类，明细只列一次。没有匹配项的类别如实记零。", "",
                  "| 现象 | 符合题数 | 代表 ID |","|---|---:|---|"])
    for item in results["case_selection"]:
        name = "—" if not item["task_id"] else f'`{item["task_id"]}`'
        lines.append(f'| {item["label"]} | {item["n"]} | {name} |')
    lines.extend(["","C 和 E 是同一条轨迹内按首次出现编号的代码与错误，跨题或跨组不可比较。"
                  "工具执行成功仅表示退出码为零。逐轮生成量含停止符，新增观察量含分隔符与下轮提示。"])
    stop = dict(turn_limit="轮次耗尽",token_limit="后缀耗尽",invalid="无效输出",text="文本作答",
                submit_answer="显式提交",early_stop="提前终止",env_failure="环境故障")
    for i, labels in chosen.items():
        a = test_data["A2"][i]
        lines.extend(["", f"### `{i}`", "", "、".join(labels)+"。", ""])
        lines.append("。".join(f'{g} {v[i]["turns"]} 轮，{stop[v[i]["stop_reason"]]}，'
                            f'{"答对" if v[i]["success"] else "未答对"}' for g,v in test_data.items())+"。")
        lines.extend(["", "| A2 轮 | 生成 token | 新增观察 token | 工具行为 |", "|---:|---:|---:|---|"])
        for event in a["_trace"]:
            lines.append(f'| {event["turn"]} | {event["generated"]} | {event["observation"]} | {_event_text(event)} |')
    lines.extend(["","逐题位置和两轮文件哈希保存在 eval_details.jsonl 与 results.json。"
                  "各组所有轮次可在 trajectory_turns.jsonl 按实验轮次、分区、组别及任务 ID 检索。"
                  "上述案例基于历史日志，不用于挑选检查点、调整候选规模或更改判分。"])
    return "\n".join(lines)+"\n"


def _r1_check(stats, original):
    differences = []
    for split in ("dev","test"):
        old = original[split]
        check(old["common_valid"] == stats[split]["common_n"], f"{split} R1 common count")
        for g,v in stats[split]["groups"].items():
            for key in ("valid","common"):
                check(v[key]["n"] == old["groups"][g][key]["tasks"] and
                      v[key]["ok"] == old["groups"][g][key]["successes"], f"{split} R1 count")
        for g,pair in old["paired"].items():
            x = stats[split]["pairs"]["A2-"+g]
            if pair["cluster_ci95"] is not None:
                check(x["ci95_pp"] and all(abs(a - b*100)<1e-9 for a,b in
                                           zip(x["ci95_pp"],pair["cluster_ci95"],strict=True)),
                      f"{split} R1 bootstrap reproduction")
    for g,n in zip(GROUPS,(21,31,25,31)):
        x = stats["test"]["groups"][g]["common"]
        if x["ok"] != n or x["n"] != 80:
            differences.append(f"- {g} 参考 {n}/80，原始记录 {score(x)}。")
    b = stats["test"]["groups"]["A2"]["behavior"]
    if pct(b["turn_rate"]) != "44.4%":
        differences.append(f'- A2 参考轮次耗尽 44.4%，原始记录 {frac(b["turn_limit"],b["n"])}。')
    return differences


def analyze(project, d):
    old = project / "runs/p3" / PARENT
    old_plan, manifest_file = old/"plan.json", project/"manifests/data_manifest.json"
    check(sha(old_plan)==PARENT_SHA,"R1 plan SHA-256")
    parent = read(old_plan)
    check(sha(manifest_file)==parent["hashes"]["manifests/data_manifest.json"], "frozen manifest changed")
    manifest = read(manifest_file)["tasks"]
    original = read(old/"summary.json")
    lock = read(d/"final_lock.json")
    plan_sha = sha(d/"plan.json")
    plan = read(d/"plan.json")
    check(plan["parent_plan"]==PARENT_SHA and plan["run"]==d.name,"R2 parent or run ID")
    if (d/"plan.sha256").is_file():
        check((d/"plan.sha256").read_text().strip() == plan_sha,"R2 plan digest")
    check(lock["plan"] == plan_sha and lock["hashes"]["B0"] == parent["student_hash"],"R2 lock or B0")
    weights = lock["hashes"]
    check(all(re.fullmatch("[0-9a-f]{64}",weights[g]) for g in GROUPS), "weight hashes")
    check(isinstance(lock["n"],int) and lock["n"]>0,"missing common prefix")
    candidates = read(d/"manifests/candidates.json")
    check(len(candidates)==len(set(candidates)) >= lock["n"] and
          all(manifest[i]["split"]=="train" for i in candidates),"candidate pool")
    hashes = {"R1/plan.json":PARENT_SHA,"R1/summary.json":sha(old/"summary.json"),
              "R1/data_manifest.json":sha(manifest_file),"R2/plan.json":plan_sha,
              "R2/final_lock.json":sha(d/"final_lock.json")}
    for file in ("diag_lock.json","manifests/diagnostic.json","manifests/candidates.json"):
        if (d/file).is_file():
            hashes["R2/"+file] = sha(d/file)
    results = dict(run_id=d.name,parent=PARENT,plan_sha256=plan_sha,n=lock["n"],weights=weights,
                   input_sha256=hashes,bootstrap=dict(seed=SEED,draws=DRAWS,unit="cluster",
                   order="first occurrence among sorted task IDs",estimator="task-weighted paired difference, pp",
                   interval=[.025,.975]),R1={},R2={},cross_round={},sensitivity={})
    paired = dict(R1={},R2={},cross_round={},sensitivity={})
    details, turns = [], []
    for split,n in SIZES.items():
        expected = parent["eval_ids"][split]
        check(n == len(set(expected)) == len(expected) and
              all(manifest[i]["split"] == split for i in expected), f"assignment {split}")
        r1 = _load_set(old,split,expected,manifest,PARENT_SHA,hashes,original=original)
        r2 = _load_set(d/"eval",split,expected,manifest,plan_sha,hashes,current=weights)
        cross = {}
        for rnd,panel in (("R1",r1),("R2",r2)):
            _public_rows(panel,rnd,split,details,turns)
            results[rnd][split],paired[rnd][split] = cohort(panel)
            cross.update({rnd+"_"+g:rows for g,rows in panel.items()})
        results["cross_round"][split],paired["cross_round"][split] = cohort(cross,cross=True)
        sensitivity = _sensitivity(d/"eval",split,r2,manifest,plan_sha,weights,hashes)
        if sensitivity:
            results["sensitivity"][split],paired["sensitivity"][split],replayed = sensitivity
            for (g,i),row in replayed.items():
                _public_rows({g:{i:row}},"R2_replay",split,details,turns)
        if split == "test":
            test_data = r2
    results["r1_differences"] = _r1_check(results["R1"],original)
    diagnostic, results["diagnostic_status"] = _diagnostic(d,parent,manifest,hashes,plan_sha,weights)
    if diagnostic:
        _public_rows(diagnostic,"R2","diagnostic",details,turns)
        results["R2"]["diagnostic"],paired["R2"]["diagnostic"] = cohort(diagnostic)
    chosen,results["case_selection"] = _case_options(test_data,paired["R2"]["test"]["common_ids"])
    outputs = {"eval_details.jsonl":"".join(map(_dump,details)),
               "trajectory_turns.jsonl":"".join(map(_dump,turns)),
               "paired.json":_dump(paired,True),
               "reports/RESULTS.md":results_md(results),
               "reports/TRAJECTORY_ANALYSIS.md":trajectory_md(results,test_data,chosen)}
    (d/"reports").mkdir(exist_ok=True)
    for name,contents in outputs.items():
        _write(d/name,contents)
    results["output_sha256"] = {name:sha(d/name) for name in outputs}
    _write(d/"results.json",_dump(results,True))
    return results


if __name__ == "__main__":
    result = analyze(Path.cwd(),D)
    print("R2 analysis verified",D.name,"N",result["n"],
          "test common",result["R2"]["test"]["common_n"],
          "R1+R2 common",result["cross_round"]["test"]["common_n"])
