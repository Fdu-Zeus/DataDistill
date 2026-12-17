"""只读验证输入文件的原始散列、格式和结构。禁止执行原始数据中的任何脚本。"""
from collections import Counter
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import warnings
import pandas as pd

from collect_files import CAP, HERE, dump, prepare, files

# OpenEnv v0.15.0 的 server/tasks.py 中 safe_file_name 的约束。
SEGMENT = re.compile(r'[A-Za-z0-9_-][A-Za-z0-9 _.()+,=@&-]*')
csv.field_size_limit(CAP)


def filename_ok(name):
    return len(name) <= 200 and '..' not in name and SEGMENT.fullmatch(name) is not None


def decode(raw):
    # 只对制表文本启用逐字节兼容解码，原始数据保持不变。
    if raw.startswith((b'\xff\xfe', b'\xfe\xff')):
        return raw.decode('utf-16'), 'utf-16'
    for enc in ('utf-8-sig', 'cp1252', 'latin1'):
        try:
            return raw.decode(enc),enc
        except UnicodeError:
            continue
    raise ValueError('不支持的编码')


def parse_delimited(text, delimiter):
    rows = csv.reader(io.StringIO(text, newline=''),delimiter=delimiter,strict=True)
    counts = Counter()
    for row in rows:
        if row and (len(row)>1 or row[0].strip()):
            counts[len(row)] += 1
    if not counts:
        return None
    mode,freq = counts.most_common(1)[0]
    return dict(rows=counts.total(),fields=mode,irregular=counts.total()-freq,separator=delimiter)


def pandas_probe(raw, codec, delimiter, text, profile):
    # 对单列、变长记录、前言及非标准引号用 pandas 严格读入。不得跳过坏行。
    offsets = [0]
    if profile and 0 < profile['irregular'] <= 10 and profile['rows'] >= 20:
        widths = []
        lines = []
        records = csv.reader(io.StringIO(text, newline=''),delimiter=delimiter,strict=True)
        for row in records:
            if row and (len(row)>1 or row[0].strip()):
                widths.append(len(row))
                lines.append(records.line_num)
        n = profile['irregular']
        if (n/len(widths) <= .1 and all(w<profile['fields'] for w in widths[:n])
                and all(w==profile['fields'] for w in widths[n:])):
            offsets.append(lines[n-1])
    for skip in offsets:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('error',pd.errors.ParserWarning)
                tab = pd.read_csv(io.BytesIO(raw),encoding=codec,sep=delimiter,skiprows=skip,
                                  on_bad_lines='error',low_memory=False)
            if tab.shape[0]>0 and tab.shape[1]>0:
                return dict(ok=True,format='pandas',separator=delimiter,codec=codec,
                            skipped_preamble=skip,rows=tab.shape[0],fields=tab.shape[1])
        except (pd.errors.ParserWarning,ValueError,UnicodeError):
            pass
    return dict(ok=False,reason='no_table',codec=codec)


def parse(path, raw):
    try:
        suffix = Path(path).suffix.lower()
        if suffix == '.json':
            obj = json.loads(raw)
            return dict(ok=isinstance(obj,(list,dict)) and bool(obj),format='json',
                        container=type(obj).__name__,count=len(obj))
        text, codec = decode(raw)
        if '\0' in text:
            return dict(ok=False,reason='NUL')
        options = ['\t',',',';','|'] if suffix=='.tsv' else [',',';','\t','|']
        candidates = []
        for sep in options:
            if sep not in text[:65536]:
                continue
            try:
                result = parse_delimited(text,sep)
            except csv.Error:
                continue
            if result and result['fields'] >= 2 and result['rows'] >= 2:
                candidates.append(result)
                if result['irregular']==0:
                    break
        if not candidates:
            return pandas_probe(raw,codec,options[0],text,None)
        info = min(candidates,key=lambda r:r['irregular']/r['rows'])
        if info['irregular']:
            return pandas_probe(raw,codec,info['separator'],text,info)
        return dict(ok=info['irregular']==0,format='delimited',codec=codec,**info)
    except (UnicodeError, ValueError, RecursionError, TypeError):
        return dict(ok=False,reason='parse_error')


def verify(out, index, meta):
    reports = {}
    for path in sorted(index):
        value = index[path]
        expected = meta[path]
        if any(expected[k] != value[k] for k in ('size','xetHash')):
            raise ValueError('下载记录与清单不一致')
        key = value['sha256']
        if not re.fullmatch('[a-f0-9]{64}',key):
            raise ValueError('文件标识异常')
        raw = (out/'files'/key).read_bytes()
        if len(raw)!=value['size'] or sha256(raw).hexdigest()!=key:
            raise ValueError('字节数或 SHA-256 校验失败')
        report = parse(path,raw)
        report['filename_ok'] = filename_ok(Path(path).name)
        reports[path] = report
    return reports


if __name__=='__main__':
    train,dev,test,meta,_ = prepare(HERE.parent.parent)
    index = json.loads((HERE/'source_files.json').read_bytes())
    reports = verify(HERE,index,meta)
    for name,rows in [('train',train),('dev',dev),('test',test)]:
        p = files(rows)
        found = p & reports.keys()
        print(name,'found',len(found),'total',len(p),'parse errors',sum(not reports[i]['ok'] for i in found),'unsafe',sum(not reports[i]['filename_ok'] for i in found))
        print([reports[i] for i in found if not reports[i]['ok']][:10])
