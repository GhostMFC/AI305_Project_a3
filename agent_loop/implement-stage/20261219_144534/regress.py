"""只复核 84190002 已冻结的 195 步，不改历史证据。"""
from pathlib import Path
import os, inspect, tempfile, resource, shutil, json, contextlib, io
from a3_teacher import recovery_regression as rg
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['A3_EXPERT_APPROVAL']=='0'
assert shutil.disk_usage('/dev/shm').free>2**30
resource.setrlimit(resource.RLIMIT_FSIZE,(32*1024**2,32*1024**2))
root=rg.ROOT/'20261219_003715'; name='2x10_advanced_84190002'
rows,state=rg.read_ledger(root); events=rg.events(rows)
p=rg.result(root,events[name+'/held_review'])['near']
assert p['step']==195 and p['side']=='near' and p['held']==list(range(5)) and p['done']==[]
# 仅改本进程函数的输出目录。保留原前缀、同点校验、接手与物理成功条件。
source=inspect.getsource(rg.cpu_check); old="root/'diagnostics'/stamp()"
assert source.count(old)==1
with tempfile.TemporaryDirectory(prefix='20261219_144534_',dir='/dev/shm') as tmp:
    scope=dict(vars(rg),scratch=Path(tmp)); log=io.StringIO()
    exec(source.replace(old,'scratch/stamp()'),scope)
    with contextlib.redirect_stdout(log):
        ok=scope['cpu_check'](root,name,'near')
    job=Path(log.getvalue().splitlines()[0]); assert job.parent==Path(tmp)
    rec=rg.read(job/'branch/receipt.json')
    assert rec['physics_only'] and not rec['export'] and rec['cut']==195
    print(json.dumps(dict(start=rg.read(job/'start.json'),end=rg.read(job/'end.json'),receipt=rec,ok=ok,temporary_bytes={f.name:f.stat().st_size for f in (job/'branch').iterdir()}),ensure_ascii=False,indent=2))
    if not ok: raise SystemExit(1)
