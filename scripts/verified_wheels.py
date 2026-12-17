import urllib.request as u,hashlib,json,concurrent.futures as cf,os,time,sys,tempfile,pathlib
from packaging.tags import sys_tags
from packaging.utils import parse_wheel_filename
P=pathlib.Path
start=time.monotonic()
cache=P('cache/local_wheels')
if not cache.exists():
    dest=tempfile.mkdtemp(prefix='dataagent_p0_wheels_',dir='/tmp')
    cache.symlink_to(dest,target_is_directory=True)
print(cache.resolve())
tags={t:i for i,t in enumerate(sys_tags())}
def get(line):
 name,v=line.strip().split('==')
 for trial in range(3):
  try:
   doc=json.load(u.urlopen('https://pypi.org/pypi/%s/%s/json'%(name,v),timeout=20))
   cand=[(min((tags.get(t,99999) for t in parse_wheel_filename(x['filename'])[3])),x['filename'],x) for x in doc['urls'] if x['filename'].endswith('.whl') and not x['yanked']]
   rank,fn,x=min(cand)
   assert rank<99999 and P(fn).name==fn
   sha=x['digests']['sha256']
   dest=cache/fn
   if dest.exists():
    with dest.open('rb') as f: assert hashlib.file_digest(f,'sha256').hexdigest()==sha
    return fn,sha
   path=cache/(fn+'.part')
   url=x['url']
   assert url.startswith('https://files.pythonhosted.org/')
   if trial==0 and x['size']>20000000:url=url.replace('files.pythonhosted.org','mirrors.huaweicloud.com/repository/pypi')
   t=time.time()
   with u.urlopen(url,timeout=40) as r,path.open('wb') as out:
    h=hashlib.sha256()
    while b:=r.read(2**20):
     out.write(b);h.update(b)
     if out.tell()>x['size']:raise ValueError('oversize')
     if time.time()-t>50 and out.tell()/(time.time()-t)<250000: raise TimeoutError()
   assert x['size']==path.stat().st_size and h.hexdigest()==sha
   path.replace(dest)
   print(name,x['size'],round(time.time()-t,2),'ok',flush=True)
   return fn,sha
  except Exception as e:
   print(name,type(e).__name__,getattr(e,'code',None),'attempt',trial,flush=True)
 raise RuntimeError('No verified wheel for '+name)
lines=[l for l in P('manifests/constraints.txt').read_text().splitlines() if '==' in l]
lines.sort(key=lambda x:0 if x.startswith(('torch=', 'nvidia-','pyarrow','triton')) else 1)
with cf.ThreadPoolExecutor(12) as ex: result=dict(ex.map(get,lines))
P('manifests/wheels.json').write_text(json.dumps(result,indent=2))
print('elapsed',time.monotonic()-start)
