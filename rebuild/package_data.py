"""按内容地址打包。每个文件包可独立解压，解压后逐文件核查 SHA-256。"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
LIMIT = 50_000_000


def put(z, path, data):
    item = ZipInfo(path)
    item.external_attr = 0o100600 << 16
    z.writestr(item, data, compress_type=ZIP_DEFLATED, compresslevel=6)


def filegroup(label):
    return f'data_files_{label:02d}.zip'


def pack_files(root):
    objects = sorted({v['sha256'] for v in json.loads((root/'source_files.json').read_bytes()).values()})
    i = 0
    summary = {}
    while i < len(objects):
        path = root/filegroup(len(summary)+1)
        tmp = path.with_suffix('.zip.tmp')
        with ZipFile(tmp,'w') as z:
            while i < len(objects):
                h = objects[i]
                raw = (root/'files'/h).read_bytes()
                if sha256(raw).hexdigest()!=h:
                    raise ValueError('文件指纹错误')
                # 数据块压缩后的最坏长度按原始长度加 1% 和 ZIP 头尾开销预留。
                if z.filelist and z.fp.tell() + len(raw)*1.01 + 1000 + 180*len(z.filelist)>LIMIT:
                    break
                put(z,'files/'+h,raw)
                i+=1
        if tmp.stat().st_size>LIMIT:
            raise ValueError('包过大')
        with ZipFile(tmp) as z:
            for name in z.namelist():
                if sha256(z.read(name)).hexdigest()!=name.split('/')[1]:
                    raise ValueError('压缩包校验失败')
        tmp.replace(path)
        summary[path.name]=dict(sha256=sha256(path.read_bytes()).hexdigest(),bytes=path.stat().st_size)
        print(path.name,path.stat().st_size,flush=True)
    (root/'packages.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n',encoding='utf-8',newline='\n')


def pack_meta(root):
    names=['collect_files.py','check_inputs.py','freeze.py','package_data.py','README_DATA.md',
           'source_files.json','input_checks.json','download_errors.json','packages.json']
    sources=[root/n for n in names]+sorted((root/'manifests').glob('*'))
    with ZipFile(root/'data_meta.zip.tmp','w') as z:
        for p in sources:
            put(z,p.relative_to(root).as_posix(),p.read_bytes())
    with ZipFile(root/'data_meta.zip.tmp') as z:
        if z.testzip() is not None:
            raise ValueError('清单包损坏')
    (root/'data_meta.zip.tmp').replace(root/'data_meta.zip')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE)
    p.add_argument('--only',choices=['files','meta','all'],default='all')
    args=p.parse_args()
    if args.only in ('files','all'):
        pack_files(args.root)
    if args.only in ('meta','all'):
        pack_meta(args.root)
