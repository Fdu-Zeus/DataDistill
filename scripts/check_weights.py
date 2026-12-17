"""Read sequentially once to validate the files in use and warm the shared filesystem cache."""
import hashlib,concurrent.futures as cf,json,time
from pathlib import Path
expected=json.loads(Path('manifests/model_files.json').read_text())['files']
def check(f):
    start=time.monotonic()
    with open(f,'rb') as fp:
        h=hashlib.file_digest(fp,'sha256').hexdigest()
    if h!=expected[f]:raise RuntimeError(f)
    print(f,h,round(time.monotonic()-start,2),flush=True)
with cf.ThreadPoolExecutor(3) as ex:
    list(ex.map(check,sorted([f for f in expected if f.endswith('.safetensors')],reverse=True)))
