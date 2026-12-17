import zipfile,hashlib,json,os,re
from pathlib import Path
d=Path('runs/p1')
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
assert sha(d/'data_meta.zip')=='4f16332630a25b755e80b25c3bacfc2a07e94316ec3a392eb7e517c924f6ba33'
with zipfile.ZipFile(d/'data_meta.zip') as z:
 for s in z.namelist():
  assert not s.startswith('/') and '..' not in s and '\\' not in s
  p=Path(s) if s.startswith('manifests/') else d/'rebuild'/s
  p.parent.mkdir(exist_ok=True,parents=True)
  if p.exists():assert p.read_bytes()==z.read(s)
  else:p.write_bytes(z.read(s))
m=json.loads(Path('manifests/data_manifest.json').read_text())
needed={h for i,v in m['tasks'].items() for h in v['files'].values()}
for s,w in json.loads((d/'rebuild/packages.json').read_text()).items():
 assert sha(d/s)==w['sha256']
 with zipfile.ZipFile(d/s) as z:
  for f in z.namelist():
   assert re.fullmatch('files/[0-9a-f]{64}',f)
   p=Path(f);b=z.read(f);assert hashlib.sha256(b).hexdigest()==p.name
   if p.name not in needed:continue
   if p.exists():assert sha(p)==p.name
   else:p.write_bytes(b)
   p.chmod(0o400)
print('checked',len(needed),sum((Path('files')/h).stat().st_size for h in needed))
for h in needed:assert sha(Path('files')/h)==h
assert sha(Path('manifests/data_manifest.json'))=='3af8169eead2f71a1eb9292534d92cf796b4cbb53b1ad8e53bbcdb5a2d60a660'
print(m['frozen'])
