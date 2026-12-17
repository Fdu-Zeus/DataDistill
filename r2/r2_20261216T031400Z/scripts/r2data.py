"""R2 数据冻结。R1 仅只读，开发和测试不解码任何 Parquet 列。"""
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
import re
import tempfile
import unicodedata

import pyarrow.parquet as pq

D = Path(__file__).resolve().parents[1]
R1 = 'p3_1797356122'
PLAN = 'ec61cc3b6e9a2251b6e4e65e023a72aef267b3a78f554798b705c7b8c36010ef'
SEED = 42
AMBIGUOUS = re.compile(
    r'\b(?:model|predict|accuracy|mean squared error|train|split|seed|hyperparameter|'
    r'feature importance|machine learning|test set|best|graph|plot|notebook|classifier|'
    r'random|prediction|benchmark|regression|correlation matrix)\b', re.I)
MODES = ('exact_short', 'exact_bool', 'numeric')


def check(condition, why):
    if not condition:
        raise ValueError(why)


def sha(path):
    h = sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def encoded(obj):
    return (json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False,
                       sort_keys=True) + '\n').encode('utf-8')


def order(ids, tasks):
    """逐项复现 R1 Corpus.order。先对原池洗牌，再过滤保留相对位置。"""
    by_cluster = defaultdict(list)
    for task in sorted(ids):
        by_cluster[tasks[task]['cluster']].append(task)
    rng = random.Random(SEED)
    for items in by_cluster.values():
        rng.shuffle(items)
    result = []
    while by_cluster:
        keys = sorted(by_cluster)
        rng.shuffle(keys)
        for key in keys:
            result.append(by_cluster[key].pop())
            if not by_cluster[key]:
                del by_cluster[key]
    return result


def verify_clusters(tasks):
    """重建 P1 来源和文件散列组成的连通分量，核验每一个簇标签。"""
    roots = {i:i for i in tasks}
    def first(i):
        while roots[i] != i:
            roots[i] = roots[roots[i]]
            i = roots[i]
        return i
    groups = {}
    for task, row in sorted(tasks.items()):
        for label in [('source', row['source'])] + [('sha', x) for x in row['files'].values()]:
            a, b = first(task), first(groups.setdefault(label, task))
            roots[max(a,b)] = min(a,b)
    for task, row in tasks.items():
        expected = 'cluster_' + sha256(first(task).encode()).hexdigest()[:20]
        check(expected == row['cluster'], 'R1 来源簇无法复现')


def train_metadata(path, tasks, train):
    """只解码训练任务的非答案字段。合规池内核对去重和静态诊断适用性。"""
    cols = ['task_id','kaggle_dataset','files','question','reward_mode','atol','rtol']
    rows = pq.ParquetFile(path).read(columns=cols).to_pylist()
    def norm(s):
        return ' '.join(unicodedata.normalize('NFKC', s).casefold().split())
    accepted = {}
    seen = set()
    train = set(train)
    for row in rows:
        i = row['task_id']
        if i not in train:
            continue
        check(i not in accepted and tasks[i]['source']==norm(row['kaggle_dataset'])
              and set(tasks[i]['files'])==set(row['files']), '训练任务来源或文件不匹配')
        key = sha256(norm(row['question']).encode('utf-8')).hexdigest()
        check(key not in seen, '训练池内存在规范化重复问题')
        seen.add(key)
        mode = row['reward_mode']
        suitable = (mode in MODES and not AMBIGUOUS.search(row['question'])
                    and all(math.isfinite(row[k]) and row[k] >= 0 for k in ('atol','rtol')))
        accepted[i] = dict(question_sha256=key, mode=mode, suitable=suitable)
    check(set(accepted)==train, '训练表缺少冻结任务')
    return accepted


def verify_inputs(path, tasks):
    used = set()
    for row in tasks.values():
        check(bool(row['files']), '任务没有输入文件')
        for name, h in row['files'].items():
            check(re.fullmatch(r'[0-9a-f]{64}',h) and 1 <= len(name) <= 200 and '..' not in name
                  and re.fullmatch(r'[A-Za-z0-9_-][A-Za-z0-9 _.()+,=@&-]*',name),
                  '文件名称或内容散列不安全')
            used.add(h)
    sizes = {}
    for h in sorted(used):
        file = path('files/'+h)
        check(file.is_file() and not file.is_symlink(), 'R1 输入对象不可达')
        sizes[h] = file.stat().st_size
        check(0 < sizes[h] <= 10*1024*1024 and sha(file)==h, 'R1 文件内容校验失败')
    return sizes


def build(path=Path):
    def read(p):
        return json.loads(path(p).read_bytes())
    parent = 'runs/p3/' + R1 + '/'
    check(sha(path('configs/formal.json')) == sha(path(parent+'plan.json')) == PLAN,
          'R1 计划哈希不匹配')
    p = read('configs/formal.json')
    check(p['seed']==42 and p['n']==64 and p['groups']==['B0','B1','A1','A2'], 'R1 训练配置漂移')
    bound = ['manifests/'+s+'.json' for s in ['data_manifest','train_ids','dev_ids','test_ids','data']]
    bound += ['scripts/corpus.py','scripts/make_plan.py','scripts/formal.py','scripts/grade_one.py',
              'upstream/envs/data_analysis_env/server/grader.py']
    for k in bound:
        check(sha(path(k))==p['hashes'][k], 'R1 快照漂移 '+k)
    manifest = read('manifests/data_manifest.json')
    tasks = manifest['tasks']
    ids = {k:read('manifests/'+k+'_ids.json') for k in ('train','dev','test')}
    check([len(ids[k]) for k in ids]==[2632,38,85], 'R1 各集合样本量不匹配')
    check(p['eval_ids']=={k:ids[k] for k in ('dev','test')}, '原正式评测序列变化')
    check(sum(map(len,ids.values()))==len(tasks) and set(sum(ids.values(),[]))==set(tasks),
          '缺失或重复任务')
    for split, members in ids.items():
        check(all(tasks[i]['split']==split for i in members),'划分不匹配')
    check(not any(manifest['overlap']['train_original_verified'].values()),
          'R1 训练池与两套原始 verified 的审计存在冲突')
    verify_clusters(tasks)
    for split, digest in manifest['parquet_sha256'].items():
        check(sha(path('upstream/'+split+'-00000-of-00001.parquet'))==digest,
              'R1 Parquet 文件变化 '+split)
    meta = train_metadata(path('upstream/train-00000-of-00001.parquet'),tasks,ids['train'])
    smoke = read('runs/p2/'+p['smoke_run']+'/summary.json')['ids']
    length = read('runs/p2/'+p['length_run']+'/inputs.json')['ids']
    probes = p['smoke_excluded']
    check(probes==smoke+length and len(set(probes))==len(probes)==21 and set(probes)<=set(ids['train']),
          '探针历史清单不一致')
    sizes = verify_inputs(path,tasks)
    check(sum(sizes.values())==manifest['file_counts']['used_bytes'] and
          len(sizes)==manifest['file_counts']['used_objects'], 'P1 原始字节或对象计数变化')
    def labels(items, key='cluster'):
        return {tasks[i][key] for i in items}
    def files(items):
        return {x for i in items for x in tasks[i]['files'].values()}
    def overlap(x,y):
        return dict(tasks=len(set(x)&set(y)),sources=len(labels(x,'source')&labels(y,'source')),
                    clusters=len(labels(x)&labels(y)),files=len(files(x)&files(y)))
    def stats(items):
        return dict(n=len(items),clusters=len(labels(items)),sources=len(labels(items,'source')),
                    unique_files=len(files(items)),difficulty=dict(Counter(tasks[i]['difficulty'] for i in items)))
    # R1 仅对探针排除同题。共享输入的不同训练任务不等同于测试集泄漏。
    raw = order(ids['train'],tasks)
    prefix = p['ids']
    expected = [i for i in raw if i not in probes][:64]
    train_history = read(parent+'training.json')
    prefix_ok = (prefix==expected and len(set(prefix))==64 and
                 all(train_history[g]['plan']==PLAN and train_history[g]['candidates']==64
                     and train_history[g]['rollouts']==64 for g in ('B1','A1','A2')))
    check(prefix_ok, 'R1 合规前缀不符，禁止用该候选顺序续训')
    # 诊断按完整来源簇预留，选中簇里的其他题也不能参加训练。
    blocked = labels(prefix+probes)
    suitable = {}
    for i in raw:
        c = tasks[i]['cluster']
        if c not in blocked and meta[i]['suitable']:
            suitable.setdefault(c, i)
    n_diag = max(n for n in (0,16,32,64) if n <= len(suitable))
    selected = random.Random(SEED).sample(sorted(suitable),n_diag)
    diag = [suitable[k] for k in selected]
    held = labels(diag)
    probe_clusters = labels(probes)
    unused_diag = [i for i in raw if tasks[i]['cluster'] in held and i not in diag]
    removed_probes = [i for i in raw if tasks[i]['cluster'] in probe_clusters and i not in prefix]
    new = [i for i in raw if i not in prefix and tasks[i]['cluster'] not in held | probe_clusters]
    candidates = prefix + new
    chosen = set(candidates)
    check(candidates == [i for i in raw if i in chosen],
          '候选相对顺序偏离原始簇轮转')
    parts = candidates + diag + unused_diag + removed_probes
    check(len(parts)==len(raw) and set(parts)==set(raw), '候选删除账目不平')
    ev = ids['dev']+ids['test']
    isolated = dict(train_eval=overlap(candidates,ev),new_probes=overlap(new,probes),
                    diagnostic_exposed=overlap(diag,candidates+probes+ev),
                    dev_test=overlap(ids['dev'],ids['test']))
    check(all(not any(x.values()) for x in isolated.values()),'存在不允许的跨集合交叉')
    check(len(held)==len(diag) and not set(prefix)&set(new),'重复诊断簇或候选')
    shared = [dict(task_id=i,order=pos+1,probe_ids=[j for j in probes if tasks[i]['cluster']==tasks[j]['cluster']])
              for pos,i in enumerate(prefix) if tasks[i]['cluster'] in probe_clusters]
    def detail(items):
        return [dict(index=n,ordinal=n+1,task_id=i,source=tasks[i]['source'],cluster=tasks[i]['cluster'],
                     difficulty=tasks[i]['difficulty'],files=tasks[i]['files'],question_sha256=meta[i]['question_sha256'],
                     reward_mode=meta[i]['mode']) for n,i in enumerate(items)]
    records = detail(candidates)
    for row in records:
        row['seed'] = SEED + row['index']
    audits = dict(
        r1_run=R1,r1_plan_sha256=PLAN,r1_manifest_sha256=p['hashes']['manifests/data_manifest.json'],
        r1_hashes={k:p['hashes'][k] for k in bound},parquet_sha256=manifest['parquet_sha256'],
        prefix_ok=prefix_ok,prefix_ids=prefix,prefix_new_id_overlap=len(set(prefix)&set(new)),
        rule='R1 的原始顺序先按 seed 42 簇轮转，再排除探针 ID。保留历史 64 题。新增排除所有探针簇与完整诊断簇，保持相对顺序。',
        seed_rule='B1、A1、A2 共用候选序列。第 1 题为索引 0，逐题 seed=42+index。第 65 题索引 64，seed=106。B1 使用贪心。',
        seed=SEED,groups=['B1','A1','A2'],initial=stats(ids['train']),r1_prefix=stats(prefix),
        candidates=stats(candidates),new=stats(new),diagnostic=stats(diag),dev=stats(ids['dev']),test=stats(ids['test']),
        candidate_count=len(candidates),diagnostic_count=len(diag),eval_ids=p['eval_ids'],
        files_checked=len(sizes),bytes_checked=sum(sizes.values()),sizes=sizes,
        excluded=dict(smoke_ids=smoke,length_ids=length,probe_clusters=sorted(probe_clusters),
                      probe_cluster_ids_removed=removed_probes,diagnostic_clusters=selected,
                      other_diagnostic_cluster_ids=unused_diag),
        r1_prefix_probe_overlap=overlap(prefix,probes),r1_prefix_probe_links=shared,
        overlap=isolated,upstream_verified_overlap=manifest['overlap']['train_original_verified'],
        prefix_stats={str(n):stats(candidates[:n]) for n in range(16,len(candidates)+1,16)},
        raw_order_sha256=sha256(encoded(raw)).hexdigest(),
        candidate_records=records,diagnostic_records=detail(diag),
        diagnostic_policy=dict(eligible_clusters=len(suitable),seed=SEED,modes=MODES,
            excluded_question_regex=AMBIGUOUS.pattern,tiers=[k for k in (16,32,64) if k<=len(diag)],
            confidence='训练来源，仅作探索性补充，不合并进 85 题。验证了模式、容差与输入适用性，未独立复算参考答案。静态筛查可能偏向简单题。',
            sample='已曝光来源整簇屏蔽。各剩余簇按原顺序取第一道合规题，用 seed 42 从排序簇名无放回抽取。未用成绩选题。'),
        limitations='同源簇与字节相同的输入一并隔离，无法保证语义近似、轻微改写或预训练暴露也被识别。')
    return candidates,diag,audits


def freeze(dest,candidates,diag,audit):
    """先核对已有产物，重复执行只允许逐字节相同的输出。"""
    dest.mkdir(mode=0o700,parents=True,exist_ok=True)
    content = {'candidates.json':encoded(candidates),'diagnostic.json':encoded(diag)}
    audit['output_sha256'] = {name:sha256(bindata).hexdigest() for name,bindata in content.items()}
    content['r2_data_audit.json'] = encoded(audit)
    for name,data in content.items():
        target=dest/name
        check(not target.is_symlink() and (not target.exists() or target.read_bytes()==data),
              '冻结记录与当前产物冲突，拒绝覆盖 '+name)
    for name,data in content.items():
        target=dest/name
        if target.exists():
            continue
        with tempfile.NamedTemporaryFile(dir=dest,delete=False) as tmp:
            tmp.write(data)
            tmp.flush()
            os.fsync(tmp.fileno())
        tmpname = Path(tmp.name)
        try:
            check(not target.exists() and not target.is_symlink(), '已有同名快照')
            os.replace(tmpname,target)
        finally:
            tmpname.unlink(missing_ok=True)
    return {name:sha(dest/name) for name in content}


if __name__=='__main__':
    candidates,diag,audit = build()
    digests = freeze(D/'manifests',candidates,diag,audit)
    print(json.dumps(dict(prefix_ok=audit['prefix_ok'],candidates=audit['candidates'],
                          diagnostic=audit['diagnostic'],probe_links=audit['r1_prefix_probe_links'],
                          sha256=digests),sort_keys=True))
