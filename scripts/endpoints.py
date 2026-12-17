from concurrent.futures import ThreadPoolExecutor
import urllib.request as u, json, time, pathlib
paths={}
for name in ['Qwen3.5-2B','Qwen3.5-9B']:
 paths[name]='https://hf-mirror.com/api/models/Qwen/'+name+'?blobs=true'
 paths[name+'_ms']='https://modelscope.cn/api/v1/models/Qwen/'+name+'/repo/files?Revision=master&Recursive=true'
for name in ['SmolDataEnvs','SmolDataEnvs-sft']:
 paths[name]='https://hf-mirror.com/api/datasets/FineEnvs/'+name+('/revision/v1.1' if name=='SmolDataEnvs' else '')
paths.update(trl='https://api.github.com/repos/huggingface/trl/commits/main',openenv='https://api.github.com/repos/openenv/OpenEnv/commits/v0.15.0',bucket='https://hf-mirror.com/api/buckets/AdithyaSK/jupyter-agent-kaggle-all/tree',pypi_trl='https://pypi.org/pypi/trl/json',pypi_openenv='https://pypi.org/pypi/openenv-core/0.15.0/json')
def fetch(k):
 try:
  with u.urlopen(paths[k],timeout=15) as r: j=json.load(r)
  if not isinstance(j,dict):print(k,'list',len(j));return
  if k.endswith('_ms'):
   j={'files':[{key:f.get(key) for key in ['Name','Size','Revision','Sha256']} for f in j['Data']['Files']]}
   print(k,j)
  elif k.startswith('pypi'):
   j={key:j['info'][key] for key in ['version','requires_dist','requires_python']}
   print(k,j['version'],[s for s in j['requires_dist'] if 'extra' not in s])
  else:
   j={key:j.get(key) for key in ['sha','siblings','safetensors']}
   print(k,j['sha'],str(j['siblings'])[:420])
  pathlib.Path('runs/p0/'+k+'.json').write_text(json.dumps(j,indent=2))
 except Exception as e:print(k,type(e).__name__,getattr(e,'code',None))
with ThreadPoolExecutor(10) as ex: list(ex.map(fetch,paths))
