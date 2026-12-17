import json,hashlib,urllib.request as ur,time,os,concurrent.futures as cf,sys
from pathlib import Path
start=time.time()
def load(p):return json.loads(Path(p).read_text())
def download(item):
    k,f,ms=item
    name=f['rfilename']
    path=Path('cache')/('Qwen3.5-'+k)/name
    path.parent.mkdir(exist_ok=True)
    lfs=f.get('lfs')
    expected=lfs['sha256'] if lfs else f['blobId']
    assert ms['Size']==f['size'] and (not lfs or expected==ms['Sha256'])
    temp=path.with_suffix(path.suffix+'.part')
    def verify(p):
        h=hashlib.sha256()
        git=hashlib.sha1(('blob %d\0'%f['size']).encode())
        with p.open('rb') as src:
            while b:=src.read(8*1024*1024):
                h.update(b)
                if not lfs: git.update(b)
        assert p.stat().st_size==f['size'] and h.hexdigest()==ms['Sha256']
        assert (h if lfs else git).hexdigest()==expected
        return h.hexdigest()
    if path.exists():return str(path),verify(path)
    t=time.time()
    for i in range(4):
        try:
            n=temp.stat().st_size if temp.exists() else 0
            if n<f['size']:
                url='https://modelscope.cn/models/Qwen/Qwen3.5-'+k+'/resolve/'+(ms['Revision'] if i==0 else 'master')+'/'+name
                req=ur.Request(url,headers={'Range':'bytes=%d-'%n} if n else {})
                with ur.urlopen(req,timeout=55) as r:
                    if r.status==206:assert r.headers['Content-Range'].startswith('bytes %d-'%n)
                    with temp.open('ab' if r.status==206 else 'wb') as w:
                        while b:=r.read(4*1024*1024):
                            w.write(b)
                            if w.tell()>f['size']:raise ValueError('oversize')
            digest=verify(temp)
            temp.replace(path)
            print(k,name,'OK',digest,round(time.time()-t,2),flush=True)
            return str(path),digest
        except Exception as e:
            print(k,name,i,type(e).__name__,getattr(e,'code',None),flush=True)
            time.sleep(1+i)
    raise RuntimeError(name)
items=[]
for k in ['2B','9B']:
    ms={x['Name']:x for x in load('runs/p0/Qwen3.5-'+k+'_ms.json')['files']}
    for f in load('manifests/'+k+'.json')['siblings']:
        name=f['rfilename']
        if name.startswith(('model.safetensors','tokenizer','config.json','chat_template.','vocab.json','merges.txt')):
            items.append((k,f,ms[name]))
items.sort(key=lambda t:-t[1]['size'])
with cf.ThreadPoolExecutor(6) as pool: results=dict(pool.map(download,items))
Path('manifests/model_files.json').write_text(json.dumps(dict(files=results,start=start,end=time.time()),indent=2))
print('verified',len(results),'elapsed',time.time()-start)
