#!/usr/bin/env python3
"""Build docs/overview.svg from the released task-level records. Standard library only."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
from xml.sax.saxutils import escape

RUN = "r2/r2_20261216T031400Z"
STUDENTS = ("B0", "B1", "A1", "A2")
LABELS = {"T0": "Teacher (9B)", "B0": "Base (2B)", "B1": "Offline SFT",
          "A1": "First-turn OPD", "A2": "Multi-turn OPD"}
DRAWS, SEED = 5000, 42


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_test(path, keys):
    buckets = {k: {} for k in keys}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["split"] != "test":
                continue
            key = row["round"], row["group"]
            task = row["task_id"]
            require(key in buckets and task not in buckets[key], f"{path}: unexpected or duplicate test record")
            require(type(row["env_failure"]) is bool and type(row["success"]) is bool and
                    not (row["env_failure"] and row["success"]), f"{path}: invalid outcome")
            buckets[key][task] = row
    return buckets


def common(rows):
    return sorted(i for i in next(iter(rows.values()))
                  if all(not v[i]["env_failure"] for v in rows.values()))


def paired(ids, reference, contrasts):
    """Compute paired point differences and task-weighted cluster percentile CIs."""
    blocks = defaultdict(list)
    for i in ids:  # Insertion order matches the original evaluation's sorted task IDs.
        blocks[reference[i]["cluster"]].append(i)
    k = len(blocks)
    require(k >= 2, "At least two distinct source clusters are required")
    size = [len(block) for block in blocks.values()]
    draws, totals, stats = {}, {}, {}
    for name, (before, after) in contrasts.items():
        diff = {i: after[i]["success"] - before[i]["success"] for i in ids}
        wins = sum(v == 1 for v in diff.values())
        losses = sum(v == -1 for v in diff.values())
        r1 = sum(before[i]["success"] for i in ids)
        stats[name] = (r1, r1 + wins - losses, wins, losses, 100 * (wins - losses) / len(ids))
        totals[name] = [sum(diff[i] for i in block) for block in blocks.values()]
        draws[name] = []
    rng = random.Random(SEED)
    for _ in range(DRAWS):
        sample = rng.choices(range(k), k=k)
        n = sum(size[j] for j in sample)
        for name, vector in totals.items():
            draws[name].append(100 * sum(vector[j] for j in sample) / n)
    for name, values in draws.items():
        values.sort()
        for q in (0.025, 0.975):
            x = (DRAWS - 1) * q
            j = int(x)
            stats[name] += (values[j] + (x - j) * (values[j+1] - values[j]),)
    return stats


def load(root):
    folder = root / RUN
    five = read_test(folder / "t0/analysis/details.jsonl", [("R2",g) for g in LABELS])
    both = read_test(folder / "eval_details.jsonl", [(r,g) for r in ("R1","R2") for g in STUDENTS])
    ref = five["R2","T0"]
    require(len(ref) == 85, "Expected 85 assigned test tasks")
    for group in (*five.values(), *both.values()):
        require(group.keys() == ref.keys(), "Mismatched test task IDs")
        require(all(group[i]["cluster"] == ref[i]["cluster"] and group[i]["source"] == ref[i]["source"]
                    for i in ref), "Mismatched source or cluster")
    for g in STUDENTS:
        require(all(five["R2",g][i][k] == both["R2",g][i][k] for i in ref
                    for k in ("success", "env_failure", "row_sha256")), "R2 student records diverged")
    left, right = common(five), common(both)
    require(all(row["five_common"] == (i in left) for b in five.values() for i,row in b.items()),
            "Five-model intersection differs from the audit")
    scores = {g: sum(five["R2",g][i]["success"] for i in left) for g in LABELS}
    rounds = paired(right, ref, {g: (both["R1",g], both["R2",g]) for g in STUDENTS})
    contrast = paired(left, ref, {"A2-B1": (five["R2","B1"], five["R2","A2"])})["A2-B1"]
    return len(ref), len(left), len(right), scores, rounds, contrast


def signed(x):
    return (f"{x:+.1f}" if abs(x) >= 0.05 else "0.0").replace("-", "−")


def figure(assigned, n5, n8, scores, rounds, contrast):
    ink, muted, faint = "#162E43", "#496176", "#DCE5EC"
    teal, rust = "#006858", "#A33B19"
    summary = ", ".join(f"{g} {scores[g]}/{n5}" for g in LABELS)
    changes = ", ".join(f"{g} {v[0]} to {v[1]}" for g,v in rounds.items())
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1088" height="530" viewBox="0 0 1088 530" '
        'role="img" aria-labelledby="title desc">',
        '<title id="title">DataAgent-OPD test results</title>',
        f'<desc id="desc">R2 accuracy on {n5} common tasks. {summary}. '
        f'Correct answers on {n8} tasks shared across both rounds. {changes}.</desc>',
        '<rect x="1" y="1" width="1086" height="528" rx="18" fill="#FFFFFF" stroke="#D1DDE6" stroke-width="2"/>',
        '<g font-family="Arial, Helvetica, sans-serif">',
    ]
    add = parts.append

    def text(x, y, value, size=20, color=ink, bold=False, anchor="start"):
        weight = "bold" if bold else "normal"
        add(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
            f'font-weight="{weight}" text-anchor="{anchor}">{escape(str(value))}</text>')

    def line(x1, y1, x2, y2, color=faint):
        add(f'<path d="M{x1} {y1} L{x2} {y2}" stroke="{color}" stroke-width="1.4"/>')

    def bar(x, y, width, color):
        add(f'<rect x="{x}" y="{y}" width="{width:.2f}" height="14" rx="3" fill="{color}"/>')

    add('<rect x="14" y="374" width="1060" height="58" rx="9" fill="#E9F7F3"/>')
    text(30, 47, "R2 test accuracy", 29, bold=True)
    text(601, 47, "Correct answers by round", 29, bold=True)
    text(30, 79, f"{n5} of {assigned} tasks valid for all five models", 19, muted)
    text(601, 79, f"{n8} of {assigned} tasks paired across all four students", 19, muted)
    for x, label, align in [(30,"Model","start"), (455,"Correct","end"), (551,"Accuracy","end"),
                            (615,"R1","middle"), (678,"R2","middle"), (747,"Gains","middle"),
                            (816,"Losses","middle"), (916,"Δ pp","end"), (1058,"95% CI","end")]:
        text(x, 120, label, 17, muted, True, align)
    line(28,134,1060,134)
    line(28,193,1060,193)
    line(575,26,575,432)
    for i, (g, label) in enumerate(LABELS.items()):
        y = 163 + 60*i
        color = teal if g=="A2" else ink
        fill = {"T0":"#24435C", "A2":teal}.get(g,"#708CA5")
        text(30,y+7,g,20,color,True)
        text(76,y+7,label,20,color,g=="A2")
        bar(236,y-7,143,"#E6EDF2" if g!="A2" else "#CBE7E0")
        bar(236,y-7,143*scores[g]/n5,fill)
        text(455,y+7,f"{scores[g]}/{n5}",20,color,False,"end")
        text(551,y+7,f"{scores[g]/n5:.1%}",21,color,True,"end")
        if g=="T0":
            text(601,y+7,"Teacher evaluated in R2 only",19,muted)
            continue
        before, after, gain, loss, delta, lo, hi = rounds[g]
        for x,v in ((615,before),(678,after),(747,gain),(816,loss)):
            text(x,y+7,v,20,color,False,"middle")
        add(f'<path d="M638 {y} h16 m-5 -5 l5 5 -5 5" fill="none" stroke="#72879A" stroke-width="1.8"/>')
        text(916,y+7,signed(delta),21,rust if hi<0 else color,True,"end")
        text(1058,y+7,f"[{signed(lo)}, {signed(hi)}]",18,color,False,"end")
    delta, lo, hi = contrast[-3:]
    text(30,470,f"R2 on {n5} tasks",19,ink,True)
    note = " The interval includes zero." if lo <= 0 <= hi else ""
    text(200,470,f"Multi-turn OPD vs. offline SFT {signed(delta)} pp (95% CI {signed(lo)} to {signed(hi)} pp).{note}",19,ink)
    text(30,504,f"pp = percentage points     •     {DRAWS:,} paired bootstrap draws by source cluster     •     One training seed",17,muted)
    add("</g>")
    add("</svg>")
    return "\n".join(parts)+"\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    out = args.output or args.root / "docs/overview.svg"
    content = figure(*load(args.root))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(content.encode("utf-8"))


if __name__ == "__main__":
    main()
