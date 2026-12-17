"""P1 公开输入文件下载。仅保留单文件不超过 10 MiB 的候选及原始 verified 数据。"""
from __future__ import annotations
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import io
import json
from pathlib import Path
import threading
import time
import unicodedata
from urllib.parse import quote, urljoin, urlsplit

import pyarrow.parquet as pq
import requests

HERE = Path(__file__).resolve().parent
REVISION = 'ebb06bebbe03350a292385cf42ef4f5d47f5e074'
BUCKET = 'AdithyaSK/jupyter-agent-kaggle-all'
BASE = 'https://huggingface.co/buckets/' + BUCKET + '/resolve/'
DIGESTS = {
    'train': '5bf2a28fa95e856b7e3f852bf2e5175ea04bb2cde821cfe4efc75fa747aefdb0',
    'eval_verified': 'ebd27176d487a9683db1ab38df8cfa79ae259d54b3f6faaccdccbb6b1cf866c1',
    'test_verified': '731e922ee29437c9cfa9cded2cbe8883c21413053b367eea880aadb2127a4574',
}
CAP = 10 * 1024 * 1024
FIELDS = ['task_id','source_row_id','files','hf_bucket','bucket_prefix',
          'kaggle_dataset','difficulty_tier','question']
LOCK = threading.Lock()
LOCAL = threading.local()


def norm(s):
    return ' '.join(unicodedata.normalize('NFKC', s).casefold().split())


def dump(path, obj):
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=False)+'\n',
                   encoding='utf-8', newline='\n')
    tmp.replace(path)


def get_rows(root, split):
    # 仅投影非答案列。题面只参与规范化哈希，不进入清单。
    raw = (root / f'{split}-00000-of-00001.parquet').read_bytes()
    if sha256(raw).hexdigest() != DIGESTS[split]:
        raise ValueError('原始任务表指纹不匹配')
    rows = pq.ParquetFile(io.BytesIO(raw)).read(columns=FIELDS).to_pylist()
    for r in rows:
        prefix = r['bucket_prefix'].strip('/')
        if r['hf_bucket'] != BUCKET or '..' in prefix.split('/'):
            raise ValueError('来源路径异常')
        yield dict(id=r['task_id'], source=norm(r['kaggle_dataset']),
                   rid=r['source_row_id'], tier=r['difficulty_tier'],
                   q=sha256(norm(r['question']).encode()).hexdigest(),
                   paths=[prefix+'/'+f for f in r['files']], names=r['files'])


def stat(rows, key):
    return {r[key] for r in rows}


def files(rows):
    return {p for r in rows for p in r['paths']}


def prepare(root):
    bucket = json.loads((root/'bucket_metadata.json').read_bytes())
    if bucket['revision'] != REVISION:
        raise ValueError('文件清单版本不匹配')
    metadata = bucket['bucket_metadata']
    train, dev, test = [list(get_rows(root, s)) for s in DIGESTS]
    if [len(train),len(dev),len(test)] != [5000,61,85]:
        raise ValueError('任务规模不匹配')
    held = dev + test
    rejected = {}
    keep = train
    def cut(reason, predicate):
        nonlocal keep
        drop = [r for r in keep if predicate(r)]
        rejected[reason] = sorted(stat(drop,'id'))
        keep = [r for r in keep if not predicate(r)]
    for k in ('source','id','rid','q'):
        avoid = stat(held, k)
        cut(k, lambda r: r[k] in avoid)
    paths = files(held)
    cut('path', lambda r: not paths.isdisjoint(r['paths']))
    cut('format', lambda r: not r['names'] or any(
        not n.lower().endswith(('.csv','.tsv','.json')) for n in r['names']))
    cut('absent', lambda r: any(p not in metadata for p in r['paths']))
    cut('size', lambda r: any(not 0 < metadata[p]['size'] <= CAP for p in r['paths']))
    for r in keep+held:
        if any('/' in n or '\\' in n or n in {'.','..'} or '\0' in n for n in r['names']):
            raise ValueError('输入文件名不安全')
    wanted = files(keep+held)
    if any(not 0 < metadata[p]['size'] <= CAP for p in wanted):
        raise ValueError('验证集文件大小异常')
    return keep,dev,test,{p:metadata[p] for p in wanted},rejected


def client():
    if not hasattr(LOCAL,'client'):
        s = requests.Session()
        s.trust_env = False
        proxy = requests.utils.get_environ_proxies(BASE).get('https')
        if proxy and not urlsplit(proxy).username and not urlsplit(proxy).password:
            s.proxies['https'] = proxy
        LOCAL.client = s
    return LOCAL.client


def download(path, info):
    url = BASE + quote(path, safe='/')
    session = client()
    for _ in range(7):
        target = urlsplit(url)
        host = target.hostname or ''
        if (target.scheme != 'https' or target.username or target.password or
             not (host == 'huggingface.co' or host.endswith(('.huggingface.co','.hf.co')))):
            raise ValueError('重定向目标异常')
        session.cookies.clear()
        with session.get(url, stream=True, allow_redirects=False,
                         headers={'Accept-Encoding':'identity'},timeout=(12,45)) as resp:
            if resp.is_redirect:
                xet = resp.headers.get('X-Xet-Hash')
                if xet and xet != info['xetHash']:
                    raise ValueError('桶中对象已变更')
                url = urljoin(url,resp.headers['Location'])
                continue
            if resp.status_code != 200:
                if resp.status_code == 429:
                    time.sleep(min(90,int(resp.headers.get('Retry-After','25'))))
                raise RuntimeError(str(resp.status_code))
            payload = resp.raw.read(info['size']+1,decode_content=True)
            if len(payload) != info['size']:
                raise ValueError('输入文件长度不符')
            return payload
    raise RuntimeError('重定向过多')


def args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path,default=HERE.parent.parent)
    p.add_argument('--out',type=Path,default=HERE)
    return p


def collect(root, out, workers=6):
    if workers not in range(1,7):
        raise ValueError('并发上限 6')
    train,dev,test,meta,_ = prepare(root)
    artifacts = out/'files'
    artifacts.mkdir(exist_ok=True,parents=True)
    index = out/'source_files.json'
    previous = json.loads(index.read_bytes()) if index.exists() else {}
    known = {}
    errors = {}
    for p,entry in previous.items():
        if p in meta and entry['xetHash']==meta[p]['xetHash']:
            sha = entry['sha256']
            if len(sha)!=64 or any(c not in '0123456789abcdef' for c in sha):
                raise ValueError('缓存键非法')
            dest = artifacts/sha
            if dest.is_file() and sha256(dest.read_bytes()).hexdigest()==sha and dest.stat().st_size==meta[p]['size']:
                known[p] = entry
    def worker(p):
        for attempt in range(5):
            try:
                payload = download(p,meta[p])
                sha = sha256(payload).hexdigest()
                if p in previous and sha != previous[p]['sha256']:
                    raise ValueError('原始文件 SHA-256 改变')
                with LOCK:
                    target = artifacts/sha
                    if not target.is_file() or sha256(target.read_bytes()).hexdigest()!=sha:
                        tmp = target.with_suffix('.tmp')
                        tmp.write_bytes(payload)
                        tmp.replace(target)
                return dict(**meta[p],sha256=sha)
            except Exception as e:
                why = type(e).__name__ + (' '+str(e) if type(e) in (RuntimeError,ValueError) else '')
                if attempt<4:
                    time.sleep(2**attempt)
        return why
    hold = files(dev+test)
    order = sorted(set(meta)-set(known),key=lambda p:(p not in hold,meta[p]['size'],p))
    start = time.monotonic()
    print('待处理',len(order),'总路径数',len(meta),'总字节',sum(i['size'] for i in meta.values()),flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(worker,p):p for p in order}
        for job in as_completed(jobs):
            p = jobs[job]
            result = job.result()
            if isinstance(result,dict):
                known[p] = result
                dump(index,known)
            else:
                errors[p] = result
                print('失败',result,flush=True)
            if (len(known)+len(errors))%20==0:
                print(len(known),'已完成',len(errors),'失败',round(time.monotonic()-start,1),'秒',flush=True)
    dump(out/'download_errors.json',errors)
    print('最终结果',len(known),'个路径',len(errors),'个失败',flush=True)
    if errors:
        raise SystemExit(2)


if __name__ == '__main__':
    parser = args()
    parser.add_argument('--workers',type=int,default=6)
    opt = parser.parse_args()
    collect(opt.inputs,opt.out,opt.workers)
