"""Code and public provenance only. Do not include datasets, weights, private logs or run state."""
from pathlib import Path
import hashlib,zipfile,json
root=Path(__file__).resolve().parent.parent
files=[root/x for x in ['README.md','README_REPRODUCTION.md','.gitignore']]
for name in ['scripts','manifests','configs']:
    files.extend(x for x in sorted((root/name).glob('*')) if x.is_file() and x.suffix in ('.py','.sh','.json','.txt','.in'))
for name in ['Qwen3.5-2B_ms.json','Qwen3.5-9B_ms.json']:
    files.append(root/'runs/p0'/name)
with zipfile.ZipFile(root/'runs/p0/source_snapshot.zip','w',zipfile.ZIP_DEFLATED) as z:
    for file in files:
        assert file.resolve().is_relative_to(root) and file.stat().st_size<1000000
        z.write(file,str(file.relative_to(root)))
print(len(files),hashlib.sha256((root/'runs/p0/source_snapshot.zip').read_bytes()).hexdigest())
