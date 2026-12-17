"""A2 每轮监督量与后训练面试复盘。仅用标准库，不加载模型或评测轨迹。

从 R1 项目根执行 python -B r2/<run>/scripts/rounds.py [--tokens-only]。
先完成 trainaudit.py，完整模式另需 r2analysis.py、five.py 的结果。
"""
import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
from statistics import median

D = Path(__file__).resolve().parents[1]
SCOPES = {"r1": "R1 原有", "added": "R2 新增", "cumulative": "锁定累计"}
TRAINS = ("B1", "A1", "A2")
FOUR = ("B0",) + TRAINS
FIVE = FOUR + ("T0",)


def check(value, explanation):
    if not value:
        raise ValueError(explanation)


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def ratio(x, n):
    return x / n if n else None


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + f".{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def pack(rows):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def source_records(folder, kind, rows, start):
    """R1 按含换行的原始字节校验，R2 仅访问锁定范围内的正式文件。"""
    old = "A2_rollouts.jsonl" if kind == "rows" else "A2_steps.jsonl"
    key = "index" if kind == "rows" else "optimizer_step"
    with (folder / old).open("rb") as f:
        historical = iter(line for line in f if line.strip())
        for row in rows:
            number = int(row[key])
            r1 = number < start if kind == "rows" else number <= start
            check(row["phase"] == ("R1" if r1 else "R2"), f"{kind} {number} 阶段错误")
            raw = next(historical, None) if r1 else (D/"train"/"A2"/kind/f"{number:05d}.json").read_bytes()
            check(raw and digest(raw) == row["record_sha256"], f"{kind} {number} 记录哈希错误")
            yield row, json.loads(raw)
        check(next(historical, None) is None, "R1 存在未覆盖记录")


def loss_keys(obj, location, output):
    """枚举结构化字段名，避免收集模型文字、用户内容或可执行代码。"""
    if isinstance(obj, dict):
        for key, value in obj.items():
            k = key.lower()
            if any(t in k for t in ("loss", "logit", "logprob", "distill", "divergence", "kl")):
                output.add(location + "." + key)
            if k not in ("roles", "input_ids", "verification"):
                loss_keys(value, location + "." + key, output)
    elif isinstance(obj, list):
        for value in obj:
            if isinstance(value, (list, dict)):
                loss_keys(value, location + "[]", output)


def audit_rows(records, candidate_ids, start, turns, keys):
    used = {}
    count = 0
    for row, raw in records:
        i = int(row["index"])
        err = f"A2 第 {i+1} 个候选"
        check(i == count and row["task_id"] == raw["task_id"] == candidate_ids[i], err + " 顺序错误")
        count += 1
        loss_keys(raw, "rollout", keys)
        roles = raw["roles"]
        targets = [[e["start"], e["end"]] for e in raw["trace"]]
        eligible = not raw["stats"]["env_failure"]
        check(row["eligible"] == str(eligible) and len(targets) <= turns, err + " 过滤规则或轮数")
        if i >= start:
            check(raw["eligible"] == eligible and raw["index"] == i, err + " 新增索引或过滤规则")
        check(json.loads(row["target_ranges"]) == (targets if eligible else []), err + " 目标区间")
        if not eligible:
            check(not row["optimizer_step"] and int(row["loss_tokens"]) == 0, err + " 环境故障参与更新")
            continue
        counts = []
        prev = 0
        check(len(roles) == len(raw["input_ids"]) and 0 < len(targets) == raw["stats"]["turns"],
              err + " 轨迹长度")
        for k, (a, b) in enumerate(targets, 1):
            check(prev < a < b <= len(roles) and raw["trace"][k-1]["turn"] == k and
                  not any(roles[prev:a]) and roles[a:b] == [k] * (b-a), err + f" 第{k}轮掩码")
            counts.append(b-a)
            prev = b
        check(not any(roles[prev:]) and sum(counts) == int(row["loss_tokens"]) ==
              raw["stats"]["generated_tokens"] and counts[0] == int(row["first_turn_tokens"]) and
              sum(counts[1:]) == int(row["later_tokens"]), err + " 首轮或后续轮 token 量")
        step = int(row["optimizer_step"])
        check(step - 1 == raw["policy_step"] == int(row["policy_step"]), err + " 更新版本")
        used[i] = (step, counts)
    check(count == len(candidate_ids), "未查全 A2 训练候选")
    return used


def audit_steps(records, used, ids, keys):
    checked = []
    steps = []
    for step, (row, raw) in enumerate(records, 1):
        loss_keys(raw, "step", keys)
        idx = json.loads(row["indices"])
        err = f"A2 第 {step} 步"
        check(step == int(row["optimizer_step"]) == raw["optimizer_step"] and
              len(idx) == raw["batch"] and raw["ids"] == [ids[i] for i in idx] and
              all(i in used and used[i][0] == step for i in idx), err + " 更新索引")
        counts = [used[i][1] for i in idx]
        tokens = sum(map(sum, counts))
        check(tokens == int(row["loss_tokens"]) == raw["loss_tokens"] == raw["teacher_scoring_tokens"]
              and tokens > 0 and math.isfinite(raw["loss"]) and float(row["loss"]) == raw["loss"],
              err + " 标量损失或监督量")
        steps.append((tokens, raw["loss"], any(len(c) > 1 for c in counts)))
        checked.extend(idx)
    check(checked == list(used), "A2 已消费样本有遗漏、重复或乱序")
    return steps


def summarize(section, counts, steps, expected, turns):
    total = sum(map(sum, counts))
    first = sum(x[0] for x in counts)
    mixed = sum(int(m) for _, _, m in steps)
    check(len(counts) == expected["exposures"] and len(steps) == expected["steps"] and
          total == expected["loss_tokens"] == expected["teacher_scoring_tokens"] ==
          sum(n for n, _, _ in steps) and first == expected["valid_first_tokens"] and
          total - first == expected["valid_later_tokens"], section + " 与 training.json 不符")
    records = []
    for k in range(turns):
        v = [x[k] for x in counts if len(x) > k]
        records.append(dict(scope=section, turn=k+1, exposures=len(counts), reached=len(v),
                            reach_rate=ratio(len(v), len(counts)), tokens=sum(v), all_tokens=total,
                            token_share=ratio(sum(v), total), mean_if_reached=ratio(sum(v), len(v)),
                            median_if_reached=median(v) if v else None,
                            mean_per_exposure=ratio(sum(v), len(counts))))
    check(sum(v["tokens"] for v in records) == total, section + " 轮次统计不闭合")
    return dict(exposures=len(counts), steps=len(steps), tokens=total, first_tokens=first,
                later_tokens=total-first, first_share=ratio(first, total), later_share=ratio(total-first, total),
                first_only_steps=len(steps)-mixed, mixed_steps=mixed,
                all_turn_mean_kl=ratio(sum(n*loss for n, loss, _ in steps), total),
                turns=records)


def training(load, hashes):
    plan = load("plan.json")
    train = load("analysis/training.json")
    lock = load("final_lock.json")
    data = load("manifests/r2_data_audit.json")
    candidates = load("manifests/candidates.json")
    start, n = train["start"], train["n"]
    check(D.name == train["run"] == plan["run"] and plan["route"] == train["route"] == "resume"
          and 0 < start == plan["start"] < n == lock["n"] <= len(candidates)
          and train["hashes"] == lock["hashes"] and train["parent_run"] == plan["parent_run"]
          and train["plan"] == lock["plan"] == hashes["plan.json"]
          and hashes["final_lock.json"] == train["lock_sha256"]
          and hashes["manifests/candidates.json"] == train["candidate_sha256"]
          and hashes["manifests/r2_data_audit.json"] == train["r2_data_sha256"] and data["prefix_ok"],
          "训练数据、计划或锁定模型不一致")
    ids = candidates[:n]
    def select(stem):
        key = "analysis/train_" + stem + ".csv"
        b = (D/key).read_bytes()
        hashes[key] = digest(b)
        check(hashes[key] == train["csv_sha256"][key], key + " 校验失败")
        return [r for r in csv.DictReader(io.StringIO(b.decode("utf-8-sig"))) if r["group"] == "A2"]
    folder = D.parents[1]/"runs"/"p3"/plan["parent_run"]
    turns = plan["settings"]["max_turns"]
    expected = train["groups"]["A2"]
    prior = expected["r1"]["steps"]
    keys = set()
    used = audit_rows(source_records(folder, "rows", select("tasks"), start), ids, start, turns, keys)
    steps = audit_steps(source_records(folder, "steps", select("steps"), prior), used, ids, keys)
    check(len(steps) == lock["groups"]["A2"]["step"], "A2 锁定步数不符")
    scopes = {}
    for label, lower, upper, subset in [
        ("r1", 0, start, steps[:prior]), ("added", start, n, steps[prior:]), ("cumulative", 0, n, steps)
    ]:
        counts = [c for i, (_, c) in used.items() if lower <= i < upper]
        scopes[label] = summarize(label, counts, subset, expected[label], turns)
    found = sorted(keys - {"step.loss", "step.loss_tokens"})
    why = ("仅保存每次优化的加权平均损失，混合轮次更新无法唯一分解为各轮 KL。"
           if not found else "检查到额外候选字段，其含义和覆盖范围未经验证。不据此估计各轮 KL。")
    result = dict(run=plan["run"], n=n, start=start, inputs=dict(hashes),
                  definition="统计实际消费的 A2 轨迹中 roles=k 的目标 token，含已生成的停止符，排除上下文与环境故障。",
                  schema_loss_keys=sorted(keys), extra_candidate_keys=found,
                  per_turn_kl=None, kl_limitation=why, scopes=scopes)
    return plan, train, data, result


def number(v, places=2):
    return "—" if v is None else f"{v:.{places}f}"


def percent(v):
    return "—" if v is None else f"{v:.1%}"


def val(x, n):
    return f"{x}/{n}（{percent(ratio(x, n))}）"


def score(row):
    return val(row["ok"], row["n"])


def interval(pair):
    ci = pair["ci95_pp"]
    return "不可估计" if ci is None else f"[{ci[0]:.2f}, {ci[1]:.2f}]"


def interpretation(pair):
    ci = pair["ci95_pp"]
    if not ci:
        return "区间不可估计，结论仅限于点估计"
    if ci[0] <= 0 <= ci[1]:
        return "区间覆盖零，这批题无法确定差异方向"
    return "区间全部高于零" if ci[0] > 0 else "区间全部低于零"


def table(lines, headings, rows):
    lines.extend(["", "| " + " | ".join(headings) + " |", "|" + "---|" * len(headings)])
    for row in rows:
        check(len(row) == len(headings), "表头与数据不匹配")
        lines.append("| " + " | ".join(map(str, row)) + " |")
    lines.append("")


def validate_eval(train, plan, load, hashes):
    original = load("results.json")
    supplement = load("t0/plan.json")
    full = load("t0/analysis/results.json")
    teacher = plan["settings"]["teacher_hash"]
    check(train["plan"] == original["plan_sha256"] == full["plan_sha256"] == supplement["parent_plan"]
          and full["supplement_sha256"] == hashes["t0/plan.json"]
          and supplement["teacher_hash"] == full["teacher_hash"] == teacher and supplement["frozen"]
          and original["weights"] == train["hashes"] and full["weights"] == dict(train["hashes"], T0=teacher)
          and original["n"] == full["n"] == train["n"], "正式评测来源或权重不一致")
    first, repeated, five = original["R2"]["test"], full["test"]["four"], full["test"]["five"]
    check(first["assigned"] == five["assigned"] == full["test"]["teacher_attempts"] == 85 and
          first["common_n"] == repeated["common_n"] >= five["common_n"] and
          first["pairs"] == repeated["pairs"] and first["exclusions"] == repeated["exclusions"] and
          all(first["groups"][g]["common"] == repeated["groups"][g]["common"] for g in FOUR),
          "四组主实验口径漂移或五组未完成")
    return original, full


def interview(plan, train, data, result, original, full):
    n = train["n"]
    cfg = plan["settings"]
    groups = train["groups"]
    prior, added, cum = [result["scopes"][k] for k in SCOPES]
    four = original["R2"]["test"]
    five = full["test"]["five"]
    primary = four["pairs"]["A2-B1"]
    comp = train["comparison"]["added"]
    t0 = five["groups"]["T0"]
    teacher = five["pairs"]["A2-T0"]
    parameter = full["parameters"]
    student_score = score(five["groups"]["A2"]["common"])
    teacher_score = score(t0["common"])
    probes = "、".join(str(x["order"]) for x in data["r1_prefix_probe_links"]) or "无"
    out = [
        "# DataAgent-OPD 后训练面试复盘", "", "## 一分钟介绍", "",
        f'我研究的是数据分析 Agent 在执行 Python、读返回值和纠错之后，继续学习教师分布有什么价值。'
        f'我用冻结的 {cfg["teacher"]} 指导 {cfg["student"]} 全参数训练，'
        f'让成功示范 SFT、首轮在线蒸馏和全轮在线蒸馏按相同顺序接触 {n} 道候选题。'
        f'四组共同有效的 {four["common_n"]} 道测试题中，A2 相对 B1 多答对 {primary["improved"]} 题，'
        f'也丢掉了 B1 答对的 {primary["regressed"]} 题，净差 {number(primary["delta_pp"])} 个百分点。'
        f'{interpretation(primary)}。五组同题上 A2 成功 {student_score}，独立运行的教师 T0 成功 {teacher_score}。'
        f'最大的解释限制是 A2 新增监督量为 A1 的 {number(comp["ratio"])} 倍，单靠这次实验无法分离监督位置和数量的影响。',
        "", "## 在线蒸馏到底改了什么", "",
        "B0 保留学生初始权重。B1 对教师贪心生成、判分成功且至少一次 Python 成功执行的轨迹做助手 token 交叉熵。"
        "A1、A2 用各自最新的学生参数采样完整轨迹，没有用答对与否筛选。每批记录采样时的策略步数，"
        "只有版本等于优化器更新前步数的轨迹才能进入这次更新。",
        "",
        f'冻结教师和学生读取同一串原始 token ID。第 i 个目标用第 i−1 位的 logits 预测，保留提示和工具观察作为上下文，'
        f'仅在掩码选中的助手位置上通过 TRL {plan["trl"][:12]} 分块计算全词表 KL(学生‖教师)，'
        f'β={cfg["loss"]["beta"]}、温度 {cfg["loss"]["temperature"]}。A1 取首轮，A2 取每一轮。'
        '例如学生选错列名并收到报错后，A2 能在这个具体上下文学习教师下一步的分布。是否学会纠错还需要看执行与答题结果。',
        "", "## 如何在单卡 20 GiB 的限制下更新全部学生参数", "",
        f'学生前向与反向使用逻辑卡 0，冻结教师前向分布在卡 1、2，卡 3–7 分担 FP32 主权重与 AdamW 状态。'
        f'BF16 模型执行前向，教师关闭梯度并排除在优化器外。每个微批 {cfg["micro_batch"]} 条，'
        f'每次更新最多累计 {cfg["accumulation"]} 条，按有效监督 token 加权，学习率 {cfg["lr"]:g}。'
        f'各组从 R1 自己的检查点续训，保留已提交尾批。每个新阶段的末尾单样本最多更新一次。',
        "",
        "核验每组 R2 首次更新，依次列出有梯度的参数张量数和 FP32 主权重变化组数。"
        + "，".join(f'{g} 为 {groups[g]["first_r2_update"]["gradient_tensors"]} / '
                   f'{groups[g]["first_r2_update"]["fp32_groups"]}' for g in TRAINS)
        + "。层组包括 24 个解码层、嵌入层和末层归一化。BF16 舍入可能掩盖一次很小的 FP32 更新。",
        "", "## 同题训练中哪些量仍然不相等", "",
        f'文件与来源隔离后训练池有 {data["initial"]["n"]} 题，预留 {data["diagnostic"]["n"]} 道独立来源诊断题，'
        f'冻结候选顺序长 {data["candidates"]["n"]}。保留 R1 的 {train["start"]} 题前缀，'
        f'新增 {train["new_distinct_ids"]} 题，累计来自 {data["prefix_stats"][str(n)]["clusters"]} 簇。'
        f'原前缀与历史探针不同题但同簇的序号为 {probes}。新增候选排除了全部探针簇和预留诊断簇。'
    ]
    rows = []
    for g in TRAINS:
        a, c = groups[g]["added"], groups[g]["cumulative"]
        rows.append([g, f'{a["exposures"]}/{a["candidates"]}', a["steps"], f'{a["loss_tokens"]:,}',
                     number(a["loss_per_candidate"], 1), f'{a["wall_s"]/3600:.2f}', c["exposures"],
                     c["steps"], f'{c["loss_tokens"]:,}'])
    table(out, ["组", "新增入训/候选", "新增步", "新增监督 token", "每新增候选", "新增训练小时",
                "累计入训", "累计步", "累计监督 token"], rows)
    b1 = groups["B1"]["added"]
    out.extend([
        f'B1 新增教师答对 {val(b1["teacher_correct"], b1["valid"])} 道环境有效题，入训还须满足 Python 条件。'
        f'历史进度快照的 68.3% 只描述训练候选上的教师表现。A1、A2 同时入训的 {comp["paired_valid"]} 道新增题中，'
        f'监督量之比 A2/A1 为 {number(comp["paired_token_ratio"])}。各组访问的学生状态、轨迹长度、更新次数和开销均需分别核对。'
        '训练小时取锁定档内工作时段，未把不同组或副本简单相加作为项目总墙钟。',
        "", "## 能否从日志中恢复分轮 KL", "",
        f'A2 本轮 {added["tokens"]:,} 个监督 token 中，首轮 {added["first_tokens"]:,}（{percent(added["first_share"])}），'
        f'后续轮 {added["later_tokens"]:,}（{percent(added["later_share"])}）。'
        f'累计监督量中，首轮和后续轮分别占 {percent(cum["first_share"])}、{percent(cum["later_share"])}。'
        '下表只统计实际进入更新的轨迹。到达率以本轮入训轨迹数为分母，条件均值只对到达该轮的轨迹计算。'
    ])
    table(out, ["助手轮次", "本轮到达/入训", "本轮监督 token", "本轮占比", "条件均值", "R1 监督 token", "累计监督 token"],
          [[x["turn"], val(x["reached"], x["exposures"]), x["tokens"], percent(x["token_share"]),
            number(x["mean_if_reached"], 1), p["tokens"], c["tokens"]]
           for x, p, c in zip(added["turns"], prior["turns"], cum["turns"])])
    out.extend([
        f'本轮有 {added["mixed_steps"]}/{added["steps"]} 次更新混合首轮和后续轮，只有 {added["first_only_steps"]} 次仅含首轮。'
        f'{result["kl_limitation"]}例如一批的损失为各轮 KL 均值按 token 数加权之和，'
        '给定权重和总均值，仍可能有多组解。仅含首轮的批次也不能代表其他批次的首轮。'
        '本次没有按 token 份额分摊损失，也没有重跑 GPU。以后可在前向时按轮次累积脱离计算图的 KL 总和与计数，额外保存直方图以观察分布。',
        "", "## 如何证明教师对照与主实验可比", "",
        f'每次正式运行独立贪心生成并执行工具，关闭思考模式。每题最多 {cfg["max_turns"]} 个助手轮、'
        f'{cfg["max_python_calls"]} 次 Python 调用，工具输出上限 {cfg["tool_output_chars"]} 字符，'
        f'提示之后的总后缀上限 {cfg["max_tokens"]} token，包括工具观察。T0 独立生成行动并按同一规则判分。'
        '训练时对学生前缀做的教师前向无法反映教师自主解决问题的成功率。',
        "",
        f'原四组交集有 {four["common_n"]}/{four["assigned"]} 题，五组交集有 {five["common_n"]}/{five["assigned"]} 题。'
        '交集剔除任一相关组的环境故障。保守口径把环境故障计为未成功。'
    ])
    table(out, ["组", "四组主实验", "五组共同有效", "本组有效", "全量保守", "环境故障"],
          [[g, score(four["groups"][g]["common"]) if g in FOUR else "—",
            score(x["common"]), score(x["valid"]), score(x["conservative"]), x["faults"]]
           for g in FIVE for x in [five["groups"][g]]])
    out.append(f'五组共同有效的 {five["clusters"]} 个来源簇按整簇配对抽样，'
               f'种子 {full["bootstrap"]["seed"]}，共 {full["bootstrap"]["draws"]:,} 次。'
               '差值按题加权，单位为百分点。改善表示前者独对，退化表示后者独对。')
    table(out, ["五组同题差值", "改善", "退化", "同对", "同错", "净差", "95% 区间"],
          [[key, x["improved"], x["regressed"], x["both_success"], x["both_fail"],
            number(x["delta_pp"]), interval(x)] for key in
           ("A2-B0", "A2-B1", "A2-A1", "A2-T0", "B1-T0", "A1-T0", "T0-B0") for x in [five["pairs"][key]]])
    dist = five["distillation"]
    out.append(f'A2 与 T0 的差值为 {number(teacher["delta_pp"])} 个百分点，{interpretation(teacher)}。'
               '差距弥合率取学生相对 B0 的成功率提升除以教师相对 B0 的提升。'
               '补充协议要求教师至少高 5 个百分点且差值区间下界大于零，比值允许为负或超过 100%。'
               + ("" if dist["report_gap_closure"] else f'本次未报告该比值，原因是{dist["gap_closure_reason"]}。'))
    table(out, ["组", "相对 B0 提升（百分点）", "T0 减学生（百分点）", "差距弥合率"],
          [[g, number(x["gain_pp"]), number(x["remaining_pp"]), percent(x["gap_closure"])]
           for g in TRAINS for x in [dist["students"][g]]])
    ex = full["a2_exhaustion"]
    paired = ex["paired"]
    delta = paired["delta_pp"]
    direction = "无法比较" if delta is None else "下降" if delta < 0 else "上升" if delta > 0 else "持平"
    out.extend([
        "## A2 的轮次耗尽改善了吗", "",
        f'按各轮 A2 自身环境有效轨迹，R1 耗尽 {score(ex["r1"])}，R2 耗尽 {score(ex["r2"])}。'
        f'在两轮四组全部有效的 {paired["n"]} 道相同题上，耗尽数从 {paired["r1"]} 变为 {paired["r2"]}，'
        f'其中 {paired["relieved"]} 题解除耗尽，{paired["new"]} 题新增耗尽。'
        f'耗尽率点估计{direction}，R2 减 R1 为 {number(delta)} 个百分点，95% 区间为 {interval(paired)}。'
        f'{interpretation(paired)}。轮次耗尽按实际终止原因计，恰在最后一轮提交答案另计。',
        "",
        '以下比较使用五组共同有效轨迹。Python 错误按执行次数统计，恢复要求报错后在后续轮成功执行且最终答对，'
        '以有报错的轨迹为分母。其余比例均以各行共同有效轨迹数为分母，重复代码和重复报错可同时出现。'
    ])
    rows, costs = [], []
    for g in FIVE:
        q = five["groups"][g]
        b, c = q["common_behavior"], q["common_cost"]
        m = b["n"]
        rows.append([g, number(b["mean_turns"]), number(b["mean_python"]), val(b["python_errors"], b["python_calls"]),
                     val(b["recovered"], b["error_episodes"]), val(b["token_limit"], m), val(b["turn_limit"], m),
                     val(b["submitted"], m), val(b["repeat_code"], m), val(b["repeat_error"], m)])
        costs.append([g, number(b["mean_generated"], 1), number(b["mean_episode"], 1), number(b["mean_total"], 1),
                      number(c["mean_generation_s"]), number(c["mean_tool_s"]), number(c["mean_wall_s"]),
                      number(c["generated_per_second"])])
    table(out, ["组", "均轮数", "均调用数", "执行错误", "恢复", "后缀耗尽", "轮次耗尽", "提交", "重复代码", "重复报错"], rows)
    out.extend(["## 参数压缩与实测成本", "",
                f'教师 {parameter["teacher"]:,} 个参数，学生 {parameter["student"]:,} 个，'
                f'教师参数量为学生的 {number(parameter["compression_factor"])} 倍，学生少 {percent(parameter["reduction_fraction"])}。'
                '下表取五组共同有效测试题的均值。完整序列含初始提示、生成与工具上下文，累计处理量含每次重新送入的前缀。'
                '生成速率按生成 token 总量除以生成秒数计算。'])
    table(out, ["组", "生成 token", "完整序列", "累计处理量", "生成秒", "工具秒", "墙钟秒", "生成 token/秒"], costs)
    window = full["throughput"]["overall"]
    out.append((f'正式评测窗口共 {window["n"]} 次任务，耗时 {window["wall_s"]/3600:.2f} 小时，'
                f'整体吞吐为 {window["episodes_per_hour"]:.1f} 次/小时，包含等待与并发重叠。'
                if window else '缺少完整起止证据，未推算整体吞吐。')
               + '学生使用单逻辑卡，教师每个副本使用两张逻辑卡。设备配置和并发度不同，无法根据参数量缩减或单题均时直接推断部署加速比。')
    out.extend(["", "## 哪些结论还需要验证", ""])
    cross = original["cross_round"]["test"]["pairs"]["R2_A2-R1_A2"]
    out.append(f'在两轮八组共同有效题上，A2 成功率变化 {number(cross["delta_pp"])} 个百分点，'
               f'95% 区间为 {interval(cross)}。原测试集经过复测，沙盒依赖预载修复也可能改变跨轮结果。'
               '单一正式训练随机种子下，来源簇区间仅刻画抽题不确定性。'
               '下一步可以按相同监督 token 预算和更新次数做首轮与全轮的配对消融，再用多个训练种子验证稳定性。')
    diag = original["R2"].get("diagnostic")
    out.extend(["", ("新来源诊断单独统计，" + "，".join(g+" 成功 "+score(diag["groups"][g]["common"]) for g in FOUR)
                    + "。它来自训练池预留簇，筛选可能偏向简单题，未并入正式测试。"
                    if diag else "未获得完整的新来源诊断成绩。预留簇没有并入正式测试。"), "",
                f'运行 {train["run"]}。详见[训练审计](TRAINING_AUDIT.md)、[逐轮监督量](../analysis/round_tokens.csv)、'
                f'[训练曲线](../analysis/Training_{n}.html)、[五组对照](FIVE_MODELS.md)、[行为与案例](TRAJECTORY_ANALYSIS.md)和[复现命令](REPRODUCE.md)。'])
    return "\n".join(out) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens-only", action="store_true", help="在正式评测结束前仅核验训练记录并输出逐轮监督量")
    args = parser.parse_args()
    hashes = {}
    def load(name):
        b = (D/name).read_bytes()
        hashes[name] = digest(b)
        return json.loads(b)
    plan, train, data, result = training(load, hashes)
    body = pack([v for scope in result["scopes"].values() for v in scope["turns"]])
    result["csv_sha256"] = digest(body.encode("utf-8"))
    if not args.tokens_only:
        original, full = validate_eval(train, plan, load, hashes)
        report = interview(plan, train, data, result, original, full)
    write(D/"analysis/round_tokens.csv", body)
    write(D/"analysis/round_tokens.json", json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    if not args.tokens_only:
        write(D/"reports/INTERVIEW.md", report)
        write(D/"analysis/interview_sources.json", json.dumps(
            dict(inputs=hashes, report_sha256=digest(report.encode("utf-8")), script_sha256=digest(Path(__file__).read_bytes()),
                 round_csv_sha256=result["csv_sha256"]), indent=2, allow_nan=False)+"\n")
    print("A2", train["n"], "新增", {k:v for k,v in result["scopes"]["added"].items() if k!="turns"},
          result["kl_limitation"], "仅训练" if args.tokens_only else "含面试复盘")


if __name__ == "__main__":
    main()
