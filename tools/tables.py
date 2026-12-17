"""Export flat, paired dev/test tables from the two rounds. No third-party packages."""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'r2/r2_20261216T031400Z'
STUDENT = ('B0', 'B1', 'A1', 'A2')
FIRST = ['R1_' + g for g in STUDENT]
SECOND = ['R2_' + g for g in STUDENT]


def export(dest):
    rows = {}
    for p in [RUN / 'eval_details.jsonl', RUN / 't0/analysis/details.jsonl']:
        for line in p.read_bytes().splitlines():
            item = json.loads(line)
            key = item['split'], item['task_id']
            record = rows.setdefault(key, dict(split=key[0], task_id=key[1], cluster=item['cluster']))
            name = item['round'] + '_' + item['group']
            outcome = 'ENV' if item['env_failure'] else int(item['success'])
            if record['cluster'] != item['cluster'] or record.setdefault(name, outcome) != outcome:
                raise ValueError('inconsistent inputs: ' + str(key))
    groups = FIRST + SECOND + ['R2_T0']
    cohorts = {'r1_four': FIRST, 'r2_four': SECOND, 'r2_five': SECOND+['R2_T0'],
               'both_rounds': FIRST+SECOND}
    dest.mkdir(exist_ok=True, parents=True)
    for split, total in [('test', 85), ('dev', 38)]:
        selected = [rows[key] for key in sorted(rows) if key[0] == split]
        if len(selected) != total:
            raise ValueError(split)
        for row in selected:
            for label, models in cohorts.items():
                row[label] = int(all(row[k] != 'ENV' for k in models))
        with (dest / f'{split}.csv').open('w', encoding='utf8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['split','task_id','cluster',*groups,*cohorts],
                                    lineterminator='\n')
            writer.writeheader()
            writer.writerows(selected)
        print(split, len(selected), {k: sum(r[k] for r in selected) for k in cohorts})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'results')
    export(parser.parse_args().out)
