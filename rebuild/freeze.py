"""P1 数据冻结。比较原始 verified 全集，固定按任务 ID 的字典序保留重复题的首条。"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import platform
import unicodedata

import pandas as pd
import pyarrow

from collect_files import args, stat, files, prepare, DIGESTS, BUCKET, REVISION, dump
from check_inputs import verify


def raw_keys(rows, index):
    return {index[p]['sha256'] for p in files(rows)}


def cluster_ids(tasks):
    # 共享任一输入字节或同 Kaggle 来源的任务形成无向图，连通分量作配对重采样单位。
    parent = {k:k for k in tasks}
    def find(x):
        while x!=parent[x]:
            parent[x]=parent[parent[x]]
            x=parent[x]
        return x
    roots={}
    for k,v in sorted(tasks.items()):
        for key in [('source',v['source'])]+[('sha256',h) for h in v['files'].values()]:
            a,b=find(k),find(roots.setdefault(key,k))
            parent[max(a,b)]=min(a,b)
    for k,v in tasks.items():
        v['cluster']='cluster_'+sha256(find(k).encode()).hexdigest()[:20]


def pair(left,right,index):
    left_paths=files(left)
    right_paths=files(right)
    name_size=lambda p:(Path(p).name.casefold(),index[p]['size'])
    return dict(task_id=len(stat(left,'id')&stat(right,'id')),
                source_row_id=len(stat(left,'rid')&stat(right,'rid')),
                source=len(stat(left,'source')&stat(right,'source')),
                question=len(stat(left,'q')&stat(right,'q')),
                paths=len(left_paths&right_paths),
                basename_size=len({name_size(p) for p in left_paths}&{name_size(p) for p in right_paths}),
                sha256=len(raw_keys(left,index)&raw_keys(right,index)))


def summarize(rows, tasks, index):
    cluster_set={tasks[r['id']]['cluster'] for r in rows}
    return dict(count=len(rows),sources=len(stat(rows,'source')),
                clusters=len(cluster_set),difficulty=dict(Counter(r['tier'] for r in rows)),
                unique_files=len(raw_keys(rows,index)))


def build(root,out):
    t,d,s,metadata,rejected=prepare(root)
    index=json.loads((out/'source_files.json').read_bytes())
    if set(index)!=set(metadata):
        raise ValueError('文件仍有漏项，不冻结')
    known={}
    for p,entry in index.items():
        if known.setdefault(entry['xetHash'],entry['sha256'])!=entry['sha256']:
            raise ValueError('同一 Xet 标识对应不同原始字节')
    checks=verify(out,index,metadata)
    dump(out/'input_checks.json',checks)
    broken={p for p,r in checks.items() if not r['ok']}
    unsafe={p for p,r in checks.items() if not r['filename_ok']}
    if (broken|unsafe)&files(d+s):
        raise ValueError('验证文件无法解析或文件名不合法，暂停并人工核验，不调整评测分母')
    def drop(why,condition):
        nonlocal t
        rejected[why]=sorted(r['id'] for r in t if condition(r))
        dead=set(rejected[why])
        t=[r for r in t if r['id'] not in dead]
    all_verified=d+s
    verified_hashes=raw_keys(all_verified,index)
    tested_hashes=raw_keys(s,index)
    dev=[r for r in d if r['source'] not in stat(s,'source')
         and r['q'] not in stat(s,'q') and raw_keys([r],index).isdisjoint(tested_hashes)]
    if len(dev)!=38 or len(s)!=85:
        raise ValueError('来源或文件发生变化，停止自动冻结')
    initial=pair(t,all_verified,index)
    drop('sha256',lambda r:not raw_keys([r],index).isdisjoint(verified_hashes))
    drop('filename',lambda r:not set(r['paths']).isdisjoint(unsafe))
    drop('parse',lambda r:not set(r['paths']).isdisjoint(broken))
    # 原始记录如两次列出完全相同的文件名，仅在只读挂载映射中合并。
    canonical={}
    for r in sorted(t,key=lambda r:r['id']):
        canonical.setdefault(r['q'],r['id'])
    drop('within_train_question',lambda r:canonical[r['q']]!=r['id'])
    banned=[i for ids in rejected.values() for i in ids]
    if len(set(banned))!=len(banned) or len(t)+len(banned)!=5000 or set(banned)&stat(t,'id'):
        raise ValueError('训练样本账目不一致')
    overlaps={'train_original_verified':pair(t,all_verified,index),
              'train_dev':pair(t,dev,index),'train_test':pair(t,s,index),'dev_test':pair(dev,s,index)}
    if any(n for pair_stats in overlaps.values() for k,n in pair_stats.items() if k!='basename_size'):
        raise ValueError('冻结后仍有交叉')
    groups={'train':t,'dev':dev,'test':s}
    tasks={}
    for name, rows in groups.items():
        for r in rows:
            if r['id'] in tasks:
                raise ValueError('任务 ID 冲突')
            tasks[r['id']]=dict(split=name,source=r['source'],difficulty=r['tier'],
                files={n:index[p]['sha256'] for n,p in zip(r['names'],r['paths'])})
    cluster_ids(tasks)
    totals={name:summarize(rows,tasks,index) for name,rows in groups.items()}
    used=raw_keys(t+dev+s,index)
    sizes={e['sha256']:e['size'] for e in index.values()}
    freq=Counter((r['source'],tuple(sorted(r['paths']))) for r in t if len(r['paths'])!=len(set(r['paths'])))
    runtime=dict(python=platform.python_version(),unicode=unicodedata.unidata_version,
                 pandas=pd.__version__,pyarrow=pyarrow.__version__)
    summary=dict(dataset='FineEnvs/SmolDataEnvs',revision=REVISION,parquet_sha256=DIGESTS,
                 bucket=BUCKET,original=dict(train=5000,eval_verified=61,test_verified=85),
                 frozen=totals,excluded_train={k:len(v) for k,v in rejected.items()},
                 before_file_filter=initial,overlap=overlaps,duplicate_name_tasks=sum(freq.values()),
                 file_counts=dict(checked_paths=len(index),checked_bytes=sum(e['size'] for e in index.values()),
                                  checked_unique_files=len(sizes),used_objects=len(used),
                                  used_bytes=sum(sizes[h] for h in used),unparseable=len(broken),
                                  invalid_filename=len(unsafe)),
                 source_files_sha256=sha256((out/'source_files.json').read_bytes()).hexdigest(),
                 runtime=runtime,tasks=tasks)
    dest=out/'manifests'
    dest.mkdir(parents=True,exist_ok=True)
    for name,rows in groups.items():
        dump(dest/(name+'_ids.json'),sorted(stat(rows,'id')))
    dump(dest/'exclusions.json',dict(train=rejected,dev_not_used=sorted(stat(d,'id')-stat(dev,'id'))))
    dump(dest/'data_manifest.json',summary)
    make_report(dest,summary,checks)
    return summary


def make_report(dest,m,checks):
    counts=m['file_counts']
    train=m['frozen']['train']
    sha=sha256((dest/'data_manifest.json').read_bytes()).hexdigest()
    lines=[
        '# P1 数据来源隔离与冻结审计','',
        f"任务表来自 FineEnvs/SmolDataEnvs，固定为 `{REVISION}`。原始 Parquet 均经 SHA-256 验证。"
        "仅读取任务标识、来源、文件信息、难度和问题列。问题只参与规范化散列，不导出题目或答案。",
        '',
        f"公开存储桶 {BUCKET} 匿名读取 {counts['checked_paths']} 个路径，共 {counts['checked_bytes']:,} 字节。"
        f"原始 SHA-256 去重后共 {counts['checked_unique_files']} 份，最终 {counts['used_objects']} 份参与任务，"
        f"部署原始字节数为 {counts['used_bytes']:,}。文件用哈希寻址，无须复制相同字节。",
        '',
        '| 划分 | 原始任务 | 冻结任务 | 易 | 中 | 难 | 来源 | 独立来源簇 | 唯一文件 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for key,n in zip(('train','dev','test'),(5000,61,85)):
        r=m['frozen'][key]
        d=r['difficulty']
        lines.append(f"| {key} | {n} | {r['count']} | {d.get('easy',0)} | {d.get('medium',0)} | {d.get('hard',0)} | {r['sources']} | {r['clusters']} | {r['unique_files']} |")
    lines+=['','## 训练池分步剔除','','各项只统计首次命中的排除原因。执行顺序见下表。','',
            '| 原因 | 排除 | 剩余 |','|---|---:|---:|']
    titles=dict(source='与任一原始 verified 的 Kaggle 来源相同',id='任务 ID 重叠',rid='原始行 ID 重叠',
                q='规范化问题重复',path='桶内路径重复',format='空文件列表或不支持的扩展名',
                absent='公开清单未返回完整文件信息',size='文件为空或单文件超过 10 MiB',
                sha256='原始 SHA-256 与任一原始 verified 输入相同',filename='文件名不满足 OpenEnv 限制',
                parse='解析未通过',within_train_question='训练池内规范化问题重复')
    left=5000
    for k,label in titles.items():
        n=m['excluded_train'][k]
        left-=n
        lines.append(f'| {label} | {n} | {left} |')
    assert left==train['count']
    lines+=['','## 结构和隔离核验','',
        '保留 test_verified 全部 85 题。eval_verified 的 23 题与测试集来源重合，剔除后保留 38 题。'
        '训练池与两套原始 verified 的并集比较，剔除开发题后也不回填训练样本。',
        '',
        '问题和来源均先做 NFKC、大小写折叠、空白折叠。问题按 UTF-8 编码后计算 SHA-256。'
        '训练池内重复问题取任务 ID 字典序第一项。多个不同问题可引用同一文件。'
        '具有相同 Kaggle 来源或任一输入字节相同的任务通过连通分量标记来源簇，供配对重采样使用。'
        '来源簇之间仍可能存在语义相关性。',
        '',
        f"排除同源、重题、缺失及不合尺寸项后，仍有 {m['before_file_filter']['sha256']} 种文件哈希跨来源重合，影响 {m['excluded_train']['sha256']} 道训练任务。"
        '分桶存储标识只用于比较元数据，文件内容均重新计算 SHA-256。',
        '',
        '| 对比 | 同源 | 重题 | 重路径 | 同名同大小 | 相同 SHA-256 |',
        '|---|---:|---:|---:|---:|---:|']
    for name,item in m['overlap'].items():
        lines.append(f"| {name} | {item['source']} | {item['question']} | {item['paths']} | {item['basename_size']} | {item['sha256']} |")
    lines+=['',
        'CSV 和 TSV 用严格解析器逐行扫描，支持逗号、制表符、分号和竖线分隔。'
        '对单列、变长或非常规引号文件补用 pandas 完整解析，不跳过坏行。'
        '若开头至多十条短前言不超过总记录的十分之一，且后续所有记录等宽，允许排除前言做结构检查。'
        'JSON 需能完整解码成非空数组或对象。编码依次按 BOM、UTF-8、Windows-1252 或 Latin-1 探测。'
        '解析记录不写回任务，保留原始字节，模型看不到解析提示。'
        f"本轮有 {sum(r.get('format')=='pandas' for r in checks.values())} 个路径使用 pandas 补检，"
        f"{sum(bool(r.get('skipped_preamble')) for r in checks.values())} 个路径识别出前言。"
        f"最终训练任务中 {m['duplicate_name_tasks']} 题重复列出同一文件名，映射只挂载一次。",
        '',
        '可解析和可读取是数据侧核验结果。它们不能证明所有任务均具备无歧义答案，也不能代替沙盒内的实际执行或模型评测。'
        '精确文件哈希检测不到改编码、行顺序或少量字段后产生的近似副本。集内近义问题仍可能存在。',
        '',
        f'冻结清单 SHA-256 为 {sha}。',''
    ]
    (dest/'data_leakage_audit.md').write_text('\n'.join(lines),encoding='utf-8',newline='\n')


if __name__=='__main__':
    parser=args()
    cfg=parser.parse_args()
    result=build(cfg.inputs,cfg.out)
    print(json.dumps({k:v for k,v in result.items() if k!='tasks'},indent=2))
