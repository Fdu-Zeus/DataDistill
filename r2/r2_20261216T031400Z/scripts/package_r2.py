"""Small integrity-checked deliverable. No unredacted model traces, data payloads, parameters, or session credentials."""
from r2base import *
import zipfile
def pack(mode):
    verify()
    assert mode in ('frozen','final')
    if mode=='final':
        # No student-only handoff. The T0 supplement is an additive dependency.
        from delivery5 import finish
        finish()
    fs={}
    def add(p,name=None):
        p=Path(p)
        if p.is_absolute():p=p.relative_to(ROOT)
        if not p.exists():return
        assert p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(ROOT)
        assert p.suffix not in ('.pt','.safetensors','.parquet','.bin','.pem','.csv.gz')
        assert p.stat().st_size<65000000
        fs[name or str(p)]=p
    for k,h in p1['hashes'].items():add(k)
    for f in ('phase_commit.txt','configs/formal.json','reports/FINAL_REPORT.md','reports/EXPERIMENT_AUDIT.md',
        'reports/P3_RESULTS.md','reports/FAILURE_ANALYSIS.md','reports/FORMAL_EXPERIMENT_PLAN.md','README_REPRODUCTION.md',
        'runs/p2/kernel_pass.json'):add(f)
    for f in ('plan.json','summary.json','training.json','paired.json','checkpoints.jsonl','B1_done.json','A1_done.json','A2_done.json'):add(R1/f)
    for p in sorted((D/'scripts').glob('*.py')):add(p)
    for p in sorted((D/'manifests').glob('*.json')):add(p)
    for p in sorted((D/'reports').glob('*.md')):add(p)
    for f in ('plan.json','plan.sha256','origin.json','infra.json','control/probe_result.json','control/runtime311.json'):add(D/f)
    for g in A:
        for k in ('parent','import'):add(D/'control'/(k+'_'+g+'.json'))
    if mode=='final':
        assert read(D/'watchdog.json')['state']=='completed'
        assert read(D/'t0/done.json')['test']==85 and read(D/'t0/complete.json')['verified']
        for folder,exts in (('t0',('*.json','*.jsonl','*.sha256')),('t0/logs',('*.jsonl',)),
            ('t0/analysis',('*.json','*.jsonl','*.csv','*.md')),('t0/control',('*.json',)),
            ('t0/control/initial',('*.json',)),('t0/original',('*.py',)),('analysis',('*.html',))):
            for ext in exts:
                for p in sorted((D/folder).glob(ext)):add(p)
        add(D/'analysis/INDEX.md','README.md')
        assert read(D/'results.json')['n']==read(D/'final_lock.json')['n']==read(D/'analysis/training.json')['n']
        assert (D/'reports/FINAL_REPORT.md').is_file() and (D/'reports/REPRODUCE.md').is_file()
        for folder,exts in (('',('*.json','*.jsonl')),('analysis',('*.csv','*.json','*.jsonl')),
                ('logs',('*.jsonl',)),('exports',('*.json',)),('control',('*.json',))):
            for ext in exts:
                for p in sorted((D/folder).glob(ext)):add(p)
        for g in A:
            assert read(D/'control'/('verified_'+g+'.json'))['bf16']==read(D/'final_lock.json')['hashes'][g]
            for p in sorted((D/'train'/g/'steps').glob('*.json')):add(p)
    name=D/(D.name+'_'+mode+'.zip')
    hsh={}
    temp=name.with_suffix('.partial')
    with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for k,v in sorted(fs.items()):
            data=v.read_bytes()
            hsh[k]=hashlib.sha256(data).hexdigest()
            z.writestr(k,data)
        z.writestr('SHA256SUMS.txt',''.join(v+'  '+k+'\n' for k,v in hsh.items()))
    with zipfile.ZipFile(temp) as z:
        assert z.testzip() is None
        for k,h in hsh.items():assert hashlib.sha256(z.read(k)).hexdigest()==h
    os.replace(temp,name)
    h=sha(name)
    name.with_suffix('.zip.sha256').write_text(h+'  '+name.name+'\n')
    print('verified zip',len(hsh),name.name,name.stat().st_size,h)
if __name__=='__main__':pack(sys.argv[1])
