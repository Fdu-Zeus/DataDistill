"""One-time transfer to the verified Python buffer adapter, between B1 cache and first update."""
from r2base import *
import fcntl
def main():
    verify()
    wrapper=D/'scripts/runtime311.py'
    meta=read(D/'control/runtime311.json')
    assert meta['sha256']==sha(wrapper)=='9d4cda1a329917fcd5063a8e3a178283dba8dbea7009d841004d84677fbd67a7' and meta['plan']==H
    pid=1863022
    n=192
    def current():
        w=read(D/'watchdog.json')
        assert w['pid']==pid and w['job']['plan']==H and w['job']['pid']==1863024
        return w
    def clean():
        assert not (D/'control/common.json').exists()
        for g in A:
            assert latest(g)==initial(g) and not list((D/'train'/g/'steps').glob('*.json'))
    clean()
    decision('checkpoint_interface_check',test=meta,transfer_script=sha(__file__),policy='wait for first complete B1 stage cache, both frozen teachers confirmed, supervisor-verified transition before first optimizer update')
    info('awaiting both teacher hashes')
    while now()<end-P['eval_reserve']-P['safety']:
        rows=lines(D/'logs/teachers.jsonl')
        if len(rows)==2:break
        assert current()['state']=='running'
        time.sleep(2)
    else:raise TimeoutError()
    assert {r['first'] for r in rows}=={1,6} and sum(v['count'] for v in rows)==n-64
    assert all(r['n']==n and r['before']==r['after']==p1['teacher_hash'] for r in rows)
    clean()
    if current()['state']=='running':
        proc=Path('/proc')/str(pid)
        argv=(proc/'cmdline').read_bytes().split(b'\0')
        assert Path(os.readlink(proc/'cwd')).resolve()==ROOT
        assert str(D.relative_to(ROOT)/'scripts/watch.py').encode() in argv
        assert current()['state']=='running' and os.getpgid(pid)==pid
        info('R2 watchdog controlled transfer',pid)
        decision('both teachers verified',proof=rows,watchdog=pid,phase=read(D/'state.json'))
        os.kill(pid,signal.SIGTERM)
    for i in range(120):
        if current()['state']=='stopped':break
        time.sleep(1)
    w=current()
    assert w['state']=='stopped' and w['job']['stop_reason']=='SIGTERM'
    clean()
    for i in range(64,n):checkrow('B1',read(cache(i)),i)
    decision('launch_with_libc_memfd_create',plan=H,adapter=sha(wrapper),cached=n-64,watchdog_exit=w['job']['exit_code'])
    info('relaunch under same verified plan and deadline')
    os.execve(str(wrapper),[str(wrapper),'-B','-u',str(D/'scripts/watch.py')],env())
if __name__=='__main__':
    with (D/'control/handover.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
