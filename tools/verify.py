"""Validate the Git snapshot and recompute reported metrics without GPU, network or packages."""
import argparse
import csv
import hashlib
import json
import math
import os
import random
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R1 = ROOT / 'runs/p3/p3_1797356122'
R2 = ROOT / 'r2/r2_20261216T031400Z'
P = ROOT / 'provenance'
STUDENTS = ('B0', 'B1', 'A1', 'A2')
SPLITS = {'test': 85, 'dev': 38}


def check(condition, label):
    if not condition:
        raise ValueError(label)


def read(path):
    return json.loads(path.read_bytes())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def files():
    index = read(P / 'FILES.json')
    original = dict(line.split('  ', 1)[::-1] for line in
                    (P / 'ORIGINAL_SHA256SUMS.txt').read_text('utf8').splitlines())
    check(len(original) == 1103, 'delivery inventory')
    root = os.environ.get('OPD_ORIGINAL_ROOT', '').rstrip('/').encode()
    moved = {'README.md': 'ARCHIVE.md',
             'reports/FINAL_REPORT.md': 'reports/originals/FINAL_REPORT.md',
             'reports/EXPERIMENT_AUDIT.md': 'reports/originals/EXPERIMENT_AUDIT.md'}
    for name, digest in original.items():
        rec = index[moved.get(name, name)]
        check(rec['original_sha256'] == digest, name)
    for name, rec in index.items():
        path = ROOT / name
        check(path.resolve().is_relative_to(ROOT), name)
        data = path.read_bytes()
        check(sha(data) == rec['sha256'], 'published digest: ' + name)
        if rec['root_substitutions']:
            check(data.count(b'/opt/dataagent-opd') == rec['root_substitutions'], name)
            if root:
                restored = data.replace(b'/opt/dataagent-opd', root)
                check(sha(restored) == rec['original_sha256'], 'unmapped digest: ' + name)
        elif rec['source'] == 'delivery':
            check(sha(data) == rec['original_sha256'], 'original digest: ' + name)
    proof = read(R2 / 't0/complete.json')
    check(proof['verified'] and proof['positions'] == 615 and proof['n'] == 720, 'completion')
    check(proof['plan'] == original[str((R2 / 'plan.json').relative_to(ROOT).as_posix())]
          == (R2 / 'plan.sha256').read_text().strip(), 'original R2 plan')
    check(proof['supplement'] == sha((R2 / 't0/plan.json').read_bytes()), 'T0 plan')
    check(read(R2 / 'plan.json')['parent_plan'] == sha((R1 / 'plan.json').read_bytes()), 'R1 plan')
    print(f"Verified {len(index)} files, {len(original)} from delivery. "
          f"Original absolute paths checked: {bool(root)}")
    return index


def training(report, index):
    def load_csv(name):
        with (R2 / 'analysis' / name).open(encoding='utf-8-sig', newline='') as f:
            return list(csv.DictReader(f))

    tasks = load_csv('train_tasks.csv')
    steps = load_csv('train_steps.csv')
    candidates = read(R2 / 'manifests/candidates.json')[:720]
    check(len(set(candidates)) == 720 and candidates[:64] == read(R1 / 'plan.json')['ids'],
          'unique candidate prefix')
    check(len(tasks) == 2160 and len(steps) == 958, 'training row counts')
    for g in STUDENTS[1:]:
        group = [r for r in tasks if r['group'] == g]
        updates = [r for r in steps if r['group'] == g]
        first = (R1 / f'{g}_steps.jsonl').read_bytes().splitlines(keepends=True)
        check(len(first) == sum(r['phase'] == 'R1' for r in updates), g + ' R1 step log')
        for row in updates:
            step = int(row['optimizer_step'])
            if row['phase'] == 'R1':
                digest = sha(first[step - 1])
            else:
                path = R2 / 'train' / g / 'steps' / f'{step:05d}.json'
                digest = index[path.relative_to(ROOT).as_posix()]['sha256']
            check(digest == row['record_sha256'], f'{g} step {step} mismatch')
        good = [r for r in group if r['eligible'] == 'True']
        check([r['task_id'] for r in group] == candidates, g + ' order')
        check([r['task_id'] for r in good] == [i for r in updates for i in json.loads(r['ids'])],
              g + ' consumed samples')
        check([int(r['optimizer_step']) for r in updates] == list(range(1, len(updates) + 1)),
              g + ' steps')
        check(all(math.isfinite(float(row[k])) for row in updates for k in ('loss', 'grad_norm')),
              g + ' optimizer finite')
        tokens = sum(int(r['loss_tokens']) for r in updates)
        check(tokens == sum(int(r['loss_tokens']) for r in good), g + ' supervision')
        check(report['training'][g] == dict(candidates=720, exposures=len(good),
                                           steps=len(updates), loss_tokens=tokens), g + ' summary')
        state = read(R2 / 'control' / f'verified_{g}.json')
        check(state['all_finite'] and state['bf16_matches_every_export_tensor']
              and state['bf16'] == report['weights'][g], g + ' weight audit record')
        new = [r for r in updates if r['phase'] == 'R2']
        loss = sum(float(r['loss']) * int(r['loss_tokens']) for r in new)
        loss /= sum(int(r['loss_tokens']) for r in new)
        ref = read(P / 'DELIVERY_AUDIT.json')['training'][g]['R2']
        check(math.isclose(loss, ref['weighted_mean_loss']), g + ' loss')
        print(f'{g}  {len(good)} exposures, {len(updates)} updates, {tokens} tokens, R2 loss {loss:.6f}')
    return set(candidates)


def dataset(path):
    data = defaultdict(dict)
    for line in path.read_bytes().splitlines():
        row = json.loads(line)
        key = (row['split'], row['round'], row['group'])
        task = row['task_id']
        check(task not in data[key], f'duplicate {key} {task}')
        check(not (row['success'] and row['env_failure']), f'fault graded correct {task}')
        check(row['suffix'] <= 4096 and row['turns'] <= 10 and row['python_calls'] <= 9,
              f'budget {key} {task}')
        data[key][task] = row
    return data


def compare(name, groups, summary, bootstrap):
    n = summary['assigned']
    ref = next(iter(groups.values()))
    check(all(q.keys() == ref.keys() for q in groups.values()) and len(ref) == n, name)
    common = [i for i in sorted(ref) if not any(q[i]['env_failure'] for q in groups.values())]
    blocks = defaultdict(list)
    for i in common:
        blocks[ref[i]['cluster']].append(i)
    check(len(common) == summary['common_n'] and len(blocks) == summary['clusters'], name)
    scores = {}
    for label, q in groups.items():
        check(all(q[i]['cluster'] == ref[i]['cluster'] for i in ref), name + ' sources')
        stats = summary['groups'][label]
        valid = [i for i in q if not q[i]['env_failure']]
        for field, ids in [('common', common), ('valid', valid), ('conservative', list(q))]:
            hits = sum(q[i]['success'] for i in ids)
            check((hits, len(ids)) == (stats[field]['ok'], stats[field]['n']),
                  f'{name} {label} {field}')
        scores[label] = sum(q[i]['success'] for i in common)
    print(name, 'n =', len(common), scores)
    sizes = list(map(len, blocks.values()))
    vectors = {}
    for pair, meta in summary['pairs'].items():
        a, b = (groups[s] for s in pair.split('-'))
        diff = {i: int(a[i]['success']) - int(b[i]['success']) for i in common}
        wins, losses = (list(diff.values()).count(x) for x in (1, -1))
        both = sum(a[i]['success'] and b[i]['success'] for i in common)
        check([wins, losses, both, len(common)-wins-losses-both] ==
              [meta[k] for k in ('improved','regressed','both_success','both_fail')], pair)
        check(math.isclose(meta['delta_pp'], 100 * (wins-losses) / len(common)), pair)
        vectors[pair] = [sum(diff[i] for i in block) for block in blocks.values()]
    if bootstrap:
        rng = random.Random(42)
        dist = defaultdict(list)
        for _ in range(5000):
            draw = rng.choices(range(len(blocks)), k=len(blocks))
            count = sum(sizes[j] for j in draw)
            for key, vector in vectors.items():
                dist[key].append(100 * sum(vector[j] for j in draw) / count)
        for pair, values in dist.items():
            cuts = statistics.quantiles(values, n=40, method='inclusive')
            check(all(math.isclose(x, y, abs_tol=1e-8) for x, y in
                      zip([cuts[0], cuts[-1]], summary['pairs'][pair]['ci95_pp'])),
                  f'{name} {pair} bootstrap CI')
    if name == 'test five':
        for g in STUDENTS[1:]:
            closure = (scores[g]-scores['B0']) / (scores['T0']-scores['B0'])
            check(math.isclose(closure, summary['distillation']['students'][g]['gap_closure']), g)
            print(f'  {g} gap closure {closure:.1%}')


def run(bootstrap):
    index = files()
    report = read(R2 / 't0/analysis/results.json')
    cross = read(R2 / 'results.json')
    seen = training(report, index)
    both = dataset(R2 / 'eval_details.jsonl')
    five = dataset(R2 / 't0/analysis/details.jsonl')
    check(sum(map(len, both.values())) == 984 and sum(map(len, five.values())) == 615, 'panels')
    for split, count in SPLITS.items():
        old = {g: both[split, 'R1', g] for g in STUDENTS}
        new = {g: five[split, 'R2', g] for g in (*STUDENTS, 'T0')}
        ids = set(new['T0'])
        check(len(ids) == count and not ids.intersection(seen), split + ' leakage')
        seen.update(ids)
        for g, q in new.items():
            for i, row in q.items():
                check(row['weight_hash'] == report['weights'][g], 'model ' + g)
                check(row['prompt_tokens'] == new['T0'][i]['prompt_tokens'], 'prompt ' + i)
                if g in STUDENTS:
                    same = both[split, 'R2', g][i]
                    check(all(row[k] == same[k] for k in ('row_sha256','env_failure','success')), i)
        four = {g: new[g] for g in STUDENTS}
        eight = {f'{r}_{g}': v for r, src in [('R1', old), ('R2', four)] for g, v in src.items()}
        compare(split + ' R1', old, cross['R1'][split], bootstrap)
        compare(split + ' four', four, report[split]['four'], bootstrap)
        compare(split + ' five', new, report[split]['five'], bootstrap)
        compare(split + ' cross', eight, cross['cross_round'][split], bootstrap)
    print('PASS' + (' including all paired cluster intervals' if bootstrap else ' (CI check skipped)'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--quick', action='store_true', help='skip cluster bootstrap')
    run(not parser.parse_args().quick)
