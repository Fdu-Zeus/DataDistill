"""Offline reports for the four frozen groups. Reads no test labels or model outputs."""
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import mean

GROUPS = ("B0", "B1", "A1", "A2")
SPLITS = ("dev", "test")
DRAWS = 5000
SEED = 42


def ratio(num, den):
    return num / den if den else None


def _read(path):
    result = {}
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for line_no, line in enumerate(f, 1):
            digest.update(line)
            row = json.loads(line)
            i, s = row["task_id"], row["stats"]
            if not i or i in result:
                raise ValueError(f"{path}:{line_no}: duplicate or empty task ID {i!r}")
            if (not isinstance(row["success"], bool) or not isinstance(s["env_failure"], bool)
                    or row["success"] and s["env_failure"] or row["grade_method"] == "not_scored"):
                raise ValueError(f"{path}:{line_no}: missing grade or inconsistent environment status")
            if not row["source"] or row["cluster"] in (None, ""):
                raise ValueError(f"{path}:{line_no}: missing source/cluster")
            if s["python_errors"] > s["python_calls"] or s["python_calls"] > 9:
                raise ValueError(f"{path}:{line_no}: inconsistent tool counts")
            # Reconstruct cross-turn corrections when traces are retained, including
            # older runs whose counters counted successful parallel calls.
            if isinstance(row.get("trace"), list) and row["trace"] and not s["env_failure"]:
                turns = [(event["turn"], call["rc"]) for event in row["trace"]
                         for call in event["calls"] if "rc" in call]
                if len(turns) != s["python_calls"] or sum(rc != 0 for _, rc in turns) != s["python_errors"]:
                    raise ValueError(f"{path}:{line_no}: tool trace/count mismatch")
                first_error = next((t for t, rc in turns if rc != 0), None)
                s["corrected"] = first_error is not None and any(t > first_error and rc == 0 for t, rc in turns)
            result[i] = {key: row[key] for key in ("stats", "success", "source", "cluster", "grade_method")}
    if not result:
        raise ValueError(f"{path}: no evaluation rows")
    return result, digest.hexdigest()


def _counts(rows, ids):
    ids = sorted(ids)
    successes = sum(rows[i]["success"] for i in ids)
    return dict(tasks=len(ids), successes=successes, success_rate=ratio(successes, len(ids)))


def _source_breakdown(rows, ids, key):
    groups = defaultdict(list)
    for i in sorted(ids):
        groups[rows[i][key]].append(i)
    return {str(k): _counts(rows, v) for k, v in groups.items()}


def _summarize(rows, common):
    assigned = sorted(rows)
    valid = [i for i in assigned if not rows[i]["stats"]["env_failure"]]
    faults = [i for i in assigned if rows[i]["stats"]["env_failure"]]
    scored = _counts(rows, valid)
    success, n = scored["successes"], len(valid)
    all_stats = [rows[i]["stats"] for i in assigned]
    def count(key):
        return sum(rows[i]["stats"][key] for i in valid)
    def rate(key):
        return ratio(count(key), n)
    errors = [i for i in valid if rows[i]["stats"]["recovery_eligible"]]
    corrected = [i for i in errors if rows[i]["stats"]["corrected"]]
    recovered = [i for i in corrected if rows[i]["success"]]
    invalid = [i for i in valid if rows[i]["stats"]["invalid_output"] or rows[i]["grade_method"] == "invalid"]
    # Inference cost includes unsuccessful and interrupted runs. Unknown CPU
    # samples stay missing, never silently added to the reported value as zero.
    terms = ("input_tokens", "generated_tokens", "observation_tokens", "total_tokens",
             "episode_seconds", "generation_seconds", "tool_seconds", "cpu_seconds",
             "startup_seconds", "wall_seconds")
    cost = {}
    for key in terms:
        values = [s[key] for s in all_stats if s.get(key) is not None]
        cost[key] = dict(n=len(values), total=sum(values) if values else None,
                         mean=mean(values) if values else None)
    return dict(assigned=len(assigned), valid=scored, common=_counts(rows, common),
                success_bounds_all=[success / len(assigned), (success + len(faults)) / len(assigned)],
                environment_failures=len(faults), environment_failure_ids=faults,
                timeouts=sum(s["timeout"] for s in all_stats), invalid_outputs=len(invalid),
                stop_reasons=dict(Counter(s["stop_reason"] for s in all_stats)),
                grade_methods=dict(Counter(r["grade_method"] for r in rows.values())),
                behavior=dict(tool_calls=count("tool_calls"), mean_tool_calls=rate("tool_calls"),
                              invalid_tool_calls=count("invalid_tool_calls"),
                              python_calls=count("python_calls"), mean_python_calls=rate("python_calls"),
                              python_errors=count("python_errors"),
                              python_error_rate=ratio(count("python_errors"), count("python_calls")),
                              submitted=count("submitted"), submit_rate=rate("submitted"),
                              answered=count("answered"), answer_rate=rate("answered"),
                              turn_limit_rate=rate("turn_limit"), token_limit_rate=rate("token_limit"),
                              mean_generated_tokens=rate("generated_tokens"), mean_total_tokens=rate("total_tokens")),
                recovery=dict(eligible=len(errors), corrected=len(corrected), recovered=len(recovered),
                              rate=ratio(len(recovered), len(errors)), eligible_ids=errors,
                              corrected_ids=corrected, recovered_ids=recovered,
                              errors_by_source=dict(Counter(rows[i]["source"] for i in errors))),
                valid_by_source=_source_breakdown(rows, valid, "source"),
                valid_by_cluster=_source_breakdown(rows, valid, "cluster"), cost=cost)


def _percentile(sorted_values, p):
    index = p * (len(sorted_values) - 1)
    lo, hi = math.floor(index), math.ceil(index)
    return sorted_values[lo] + (index - lo) * (sorted_values[hi] - sorted_values[lo])


def _paired(a2, baseline, common):
    classes = ("both_fail", "improved", "regressed", "both_success")
    result = {k: [] for k in (*classes, "unpaired")}
    by_cluster = defaultdict(list)
    by_source = defaultdict(list)
    for i in sorted(a2):
        if i not in common:
            result["unpaired"].append(i)
            continue
        new, old = int(a2[i]["success"]), int(baseline[i]["success"])
        result[classes[2 * old + new]].append(i)
        by_cluster[a2[i]["cluster"]].append(new - old)
        by_source[a2[i]["source"]].append(new - old)
    groups = [(sum(deltas), len(deltas)) for deltas in by_cluster.values()]
    delta = ratio(sum(x for x, _ in groups), len(common))
    ci = None
    if len(groups) > 1:
        rng = random.Random(SEED)
        dist = []
        for _ in range(DRAWS):
            sample = rng.choices(groups, k=len(groups))
            dist.append(sum(d for d, _ in sample) / sum(n for _, n in sample))
        dist.sort()
        ci = [_percentile(dist, p) for p in (.025, .975)]
    details = dict(counts={k: len(v) for k, v in result.items()},
                   tasks=len(common), clusters=len(groups), delta=delta, cluster_ci95=ci,
                   source_macro_delta=mean(mean(v) for v in by_source.values()) if by_source else None,
                   by_source={k: {"tasks": len(v), "delta": mean(v)} for k, v in by_source.items()},
                   by_cluster={str(k): {"tasks": len(v), "delta": mean(v)} for k, v in by_cluster.items()})
    return details, result


def _pct(value):
    return "—" if value is None else f"{value:.1%}"


def _num(value):
    return "—" if value is None else f"{value:.2f}"


def _score(sub):
    return f'{sub["successes"]}/{sub["tasks"]} ({_pct(sub["success_rate"])})'


def _md(summary):
    doc = ["# P3 四组独立评测", "",
           "B0 为原始学生，B1 为离线教师 SFT，A1 仅蒸馏首轮，A2 蒸馏所有学生轮次。"
           "以下统计只使用已保存的逐题判分。破折号表示分母为零或未测量。", "",
           "配对结果以四组都未发生环境故障的任务为准，所有比较共用同一组 ID。"
           "同时列出各组自身有效结果和全分派区间。区间两端分别假定未完成判分的任务全错或全对。"
           "模型无效输出、超轮或超长未作答均保留在有效分母中。超时包含在环境故障中。", ""]
    for split, title in (("test", "正式测试"), ("dev", "开发验证")):
        section = summary[split]
        groups = section["groups"]
        doc.extend([f"## {title}", "",
                    f'分派 {section["assigned"]} 题，四组共同有效 {section["common_valid"]} 题，'
                    f'涉及 {section["common_clusters"]} 个独立划分的数据源簇。', "",
                    "| 组别 | 共同有效成功率 | 本组有效成功率 | 全分派区间 | 环境故障 | 超时 | 无效输出 |",
                    "|---|---|---|---|---:|---:|---:|"])
        for g, v in groups.items():
            low, high = v["success_bounds_all"]
            doc.append(f'| {g} | {_score(v["common"])} | {_score(v["valid"])} | {_pct(low)} 至 {_pct(high)} | '
                       f'{v["environment_failures"]} | {v["timeouts"]} | {v["invalid_outputs"]} |')
        doc.extend(["", "### A2 相对各组的逐题变化", "",
                    "| 对照 | 同成 | 同败 | 改善 | 退化 | 成功率差（百分点） | 聚类 95% 区间（百分点） | 逐来源等权差（百分点） |",
                    "|---|---:|---:|---:|---:|---:|---|---:|"])
        def pp(x):
            return "—" if x is None else f"{100*x:+.2f}"
        for g, p in section["paired"].items():
            c, ci = p["counts"], p["cluster_ci95"]
            interval = " 至 ".join(map(pp, ci)) if ci else "—"
            doc.append(f'| {g} | {c["both_success"]} | {c["both_fail"]} | {c["improved"]} | {c["regressed"]} | '
                       f'{pp(p["delta"])} | {interval} | {pp(p["source_macro_delta"])} |')
        doc.extend(["", "### 工具使用与恢复", "",
                    "| 组别 | 每题工具请求 | 无效请求总数 | Python 错误/执行 | 错后执行成功 | 最终恢复/有错题 | 显式提交率 | 含文本作答率 | 耗尽轮次 | 耗尽 token |",
                    "|---|---:|---:|---|---:|---|---:|---:|---:|---:|"])
        for g, v in groups.items():
            b, r = v["behavior"], v["recovery"]
            doc.append(f'| {g} | {_num(b["mean_tool_calls"])} | {b["invalid_tool_calls"]} | {b["python_errors"]}/'
                       f'{b["python_calls"]} ({_pct(b["python_error_rate"])}) | {r["corrected"]} | '
                       f'{r["recovered"]}/{r["eligible"]} ({_pct(r["rate"])}) | {_pct(b["submit_rate"])} | '
                       f'{_pct(b["answer_rate"])} | {_pct(b["turn_limit_rate"])} | {_pct(b["token_limit_rate"])} |')
        doc.extend(["", "### 全部分派任务的推理与环境成本", "",
                    "| 组别 | 题均生成 token | 题均输入加生成 token | 累计生成 token | 累计重复预填 token | 生成秒 | 工具等待秒 | 沙盒 CPU 秒 | 逐题总时长之和（秒） |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for g, v in groups.items():
            c = v["cost"]
            doc.append(f'| {g} | {_num(c["generated_tokens"]["mean"])} | {_num(c["total_tokens"]["mean"])} | '
                       f'{c["generated_tokens"]["total"]} | {c["input_tokens"]["total"]} | '
                       f'{_num(c["generation_seconds"]["total"])} | {_num(c["tool_seconds"]["total"])} | '
                       f'{_num(c["cpu_seconds"]["total"])} | {_num(c["wall_seconds"]["total"])} |')
        doc.append("")
    doc.extend(["## 口径与限制", "",
                "- 行为指标按本组有效任务统计。请求包含无效调用、并列调用和显式提交，Python 执行只计实际运行。"
                "无效输出指未作答或判分器入口拒绝的格式。纯文本答案由 OpenEnv 提取。",
                "- 恢复分母为至少一次 Python 返回非零退出码的有效任务。首次出错后在后续助手轮次中至少一次执行成功且最终答对才计恢复。同轮并列调用不能计作纠错。"
                "错误任务构成可能因模型而异，详见 summary.json 的 recovery 字段。",
                "- 每轮重新输入完整上下文。预填量累计所有轮次的上下文长度，含同一前缀的重复计算。"
                "逐题时间相加会重复计入并行时间，不能直接折算为墙钟或 GPU 小时。CPU 时间仅计沙盒进程。",
                "- 配对差为 A2 减对照组。按 cluster 有放回抽样 5,000 次，每次带入整簇任务并按任务数加权，"
                "随机种子 42。若不足两个簇则不报告区间。逐来源等权差先在每个来源内平均，再跨来源平均。",
                "- 区间只刻画当前任务簇的抽样波动，未计入训练随机性，多次比较未校正。"
                "多轮蒸馏使用的监督量和算力可能不同，不能仅凭分数差归因于多轮信用分配。",
                "- paired.json 保留各类别的任务 ID 与环境故障记录。summary.json 含各来源明细、原始结果文件哈希和成本样本数。", ""])
    return "\n".join(doc)


def report(root):
    root = Path(root).resolve()
    manifest = next((p / "manifests" for p in (root, *root.parents)
                     if (p / "manifests/dev_ids.json").is_file()), None)
    summary = dict(groups=list(GROUPS), bootstrap=dict(seed=SEED, draws=DRAWS, unit="cluster"),
                   input_sha256={}, manifest_checked=bool(manifest))
    paired, seen = {}, set()
    for split in SPLITS:
        data = {}
        for g in GROUPS:
            path = root / f"{g}_{split}.jsonl"
            data[g], summary["input_sha256"][path.name] = _read(path)
        ref = data["B0"]
        if seen.intersection(ref):
            raise ValueError("Development and test IDs overlap")
        seen.update(ref)
        if manifest:
            expected = json.loads((manifest / f"{split}_ids.json").read_text(encoding="utf-8"))
            if len(expected) != len(ref) or set(expected) != set(ref):
                raise ValueError(f"{split} does not cover frozen IDs")
        for group, rows in data.items():
            if rows.keys() != ref.keys():
                raise ValueError(f"Different task IDs for {group}/{split}")
            if any(rows[i][key] != ref[i][key] for i in ref for key in ("cluster", "source")):
                raise ValueError(f"Source or cluster mismatch in {group}/{split}")
        failures = {i: [g for g, rows in data.items() if rows[i]["stats"]["env_failure"]] for i in sorted(ref)}
        failures = {i: gs for i, gs in failures.items() if gs}
        common = set(ref) - failures.keys()
        section = dict(assigned=len(ref), common_valid=len(common),
                       common_clusters=len({ref[i]["cluster"] for i in common}),
                       groups={g: _summarize(rows, common) for g, rows in data.items()}, paired={})
        paired[split] = dict(environment_failures=failures)
        for group in GROUPS[:-1]:
            section["paired"][group], paired[split][group] = _paired(data["A2"], data[group], common)
        summary[split] = section
    outputs = {"summary.json": json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False),
               "paired.json": json.dumps(paired, ensure_ascii=False, indent=2, allow_nan=False),
               "P3_RESULTS.md": _md(summary)}
    for name, content in outputs.items():
        tmp = root / (name + ".partial")
        tmp.write_text(content + "\n", encoding="utf-8")
        tmp.replace(root / name)
    return summary


if __name__ == "__main__":
    import argparse
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    report(cli.parse_args().root)
