import json, sys, collections, re, requests, time
from urllib.parse import urlsplit, urljoin
from pathlib import Path
from metadata_audit import read_rows, unique, KEYS, SPLITS, REVISION
from fetch_fixture import BUCKET, check_split

CAP=10*1024*1024
BASE='https://huggingface.co/api/buckets/'+BUCKET+'/tree'

def load(root):
    check_split(root,root/'data.json')
    t,d,s=[list(read_rows((root/(sp+'-00000-of-00001.parquet')).read_bytes(),sp)) for sp in SPLITS]
    avoid={k:unique(d+s,k) for k in KEYS}
    keep=[r for r in t if r['formats_only'] and all(r[k].isdisjoint(avoid[k]) for k in KEYS)]
    return keep,d,s

def getpages(want):
    session=requests.Session()
    session.trust_env=False
    proxy=requests.utils.get_environ_proxies(BASE).get('https')
    if proxy and not urlsplit(proxy).username and not urlsplit(proxy).password:
        session.proxies['https']=proxy
    url=BASE+'?recursive=true&limit=1000'
    start=time.monotonic()
    data={}
    pages=0
    complete=False
    # Anonymous read-only bulk metadata lookup per HF get_bucket_paths_info.
    # Paginate the tree only if the requested paths are not all resolved.
    ordered=sorted(want)
    for i in range(0,len(ordered),250):
        session.cookies.clear()
        try:
            r=session.post(BASE.removesuffix('tree')+'paths-info',
                           json={'paths':ordered[i:i+250]},timeout=(7,15),allow_redirects=False)
        except requests.RequestException as e:
            print(type(e).__name__,file=sys.stderr,flush=True)
            break
        if r.status_code!=200:
            print('HTTP',r.status_code,file=sys.stderr,flush=True)
            break
        for item in r.json():
            if item['type']=='file' and item['path'] in want:
                data[item['path']]={'size':item['size'],'xetHash':item.get('xetHash')}
        print('paths-info',len(data),len(want),file=sys.stderr,flush=True)
    else:
        return data,pages,complete
    while url and time.monotonic()-start<130:
        if not url.startswith(BASE+'?'):raise ValueError('unexpected HF page URL')
        session.cookies.clear()
        for attempt in range(3):
            try:
                r=session.get(url,timeout=(7,15),allow_redirects=False)
                if r.status_code==200:break
                print('HTTP',r.status_code,file=sys.stderr,flush=True)
            except requests.RequestException as e:
                print(type(e).__name__,file=sys.stderr,flush=True)
        else:break
        for item in r.json():
            if item['type']=='file' and item['path'] in want:
                data[item['path']]={'size':item['size'],'xetHash':item.get('xetHash')}
        pages+=1
        print(pages,len(data),len(want),file=sys.stderr,flush=True)
        if len(data)==len(want):break
        link=r.links.get('next',{}).get('url')
        if not link:
            complete=True
            break
        url=urljoin(BASE,link)
    return data,pages,complete

def paths(r):
    if any(b!=BUCKET for b,p,n in r['file_path']):raise ValueError('Unexpected bucket')
    return {p+'/'+n for b,p,n in r['file_path']}

def allpaths(rows):
    return {f for r in rows for f in paths(r)}

def audit(root):
    t,d,s=load(root)
    data,pages,complete=getpages(allpaths(t+d+s))
    def ids(r):
        return {data[f]['xetHash'] for f in paths(r) if f in data and data[f]['xetHash']}
    def allids(rows):
        return {v for r in rows for v in ids(r)}
    def ready(r):
        return all(f in data and 0<data[f]['size']<=CAP for f in paths(r))
    def stats(rows,held):
        files=allpaths(rows)
        ok=[r for r in rows if ready(r)]
        exact=allids(held)
        matches=[r for r in ok if ids(r)&exact]
        cross=[r for r in ok if any(ids(r)&ids(h) and not r['source']&h['source'] for h in held)]
        safe=[r for r in ok if not ids(r)&exact]
        return dict(tasks=len(rows),sources=len(unique(rows,'source')),paths=len(files),
            found=len(files&data.keys()),with_xetHash=sum(bool(data[f]['xetHash']) for f in files&data.keys()),
            size_excluded_paths=sum(not 0<data[f]['size']<=CAP for f in files&data.keys()),
            tasks_with_unlisted_file=sum(not paths(r)<=data.keys() for r in rows),
            size_ok_tasks=len(ok),size_ok_sources=len(unique(ok,'source')),
            size_ok_xet_shared_distinct=len(allids(ok)&exact),size_ok_xet_match_tasks=len(matches),
            size_ok_different_source_xet_match_tasks=len(cross),
            size_ok_without_known_xet_overlap=len(safe),remaining_sources=len(unique(safe,'source')),
            remaining_unique_paths=len(allpaths(safe)),remaining_difficulty=dict(collections.Counter(r['tier'] for r in safe)),
            remaining_bytes=sum(data[f]['size'] for f in allpaths(safe)))
    return dict(revision=REVISION,api=[BASE.removesuffix('tree')+'paths-info',BASE],pages=pages,tree_exhausted=complete,
        note='xetHash is a bucket content identifier, not raw file SHA-256. No file downloaded, no frozen split or runtime check.',
        train_vs_verified=stats(t,d+s),dev_vs_test=stats(d,s),test_vs_dev=stats(s,d),
        dev_after_source_filter_vs_test=stats([r for r in d if not r['source']&unique(s,'source')],s),
        bucket_metadata=data)

if __name__=='__main__':
    print(json.dumps(audit(Path('.')),sort_keys=True,indent=2))
