"""只允许复查原失败点；无相机回归不生成数据、不改变原账本。"""
from pathlib import Path
import os
import sys
import time
from .recovery_pool import ROOT, read, write, scene, now_text
from .recovery import stamp, events, result, work
from .ledger import read_ledger


def cpu_check(root, name, side):
    from .recovery_sim.takeover import recover
    scene(name)
    if (os.getenv('A3_RECOVERY') != '1' or root.resolve().parent != ROOT or
            side not in ('near','far') or os.getenv('CUDA_VISIBLE_DEVICES') != ''):
        raise PermissionError('只允许指定案件的 CPU 复核')
    rows, state = read_ledger(root); done = events(rows)
    old = done[name+'/'+side]
    if state['tail_partial'] or old['ok'] or not done[name+'/held_review']['ok']:
        raise ValueError('不是持五原点失败')
    point = result(root, done[name+'/held_review'])[side]
    rec = read(work(root,old)/'branch/receipt.json')
    if rec['cut'] != point['step'] or 'batch phase timeout' not in str(rec.get('failure_reason')):
        raise ValueError('不属于已知运输停滞')
    job = root/'diagnostics'/stamp(); job.mkdir(parents=True)
    write(job/'start.json',dict(pid=os.getpid(),time=now_text(),point=point,original=old['attempt_id']))
    begin=time.monotonic(); print(job,flush=True)
    try:
        r=recover(root/name/'student', job/'branch', point, physics_only=True)
        print({k:r.get(k) for k in ('error','chain_ok','success','safety','phase','failure_reason','cookies_in_target','transit_adjustment','steps')})
        return bool(r['chain_ok'] and r['success'] and not r['export'])
    finally:
        write(job/'end.json',dict(time=now_text(),seconds=time.monotonic()-begin))

if __name__=='__main__':
    sys.exit(0 if cpu_check(ROOT/sys.argv[1],sys.argv[2],sys.argv[3]) else 1)
