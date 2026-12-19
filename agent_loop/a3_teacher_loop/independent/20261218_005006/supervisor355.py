import os,sys,time,json,fcntl,subprocess as sp,signal,traceback
from pathlib import Path
from datetime import datetime
C=Path(__file__).resolve().parent
from eval_common import R,P,TOTAL_SECONDS,GPU_FREE_MIB,context
if R.name!='20261218_005006' or C.name!=R.name: raise RuntimeError('本轮目录不符')
boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
def identity(pid):return dict(pid=pid,boot=boot,start_ticks=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[19],host=os.uname().nodename)
def record(name,**data):
 with (R/name).open('x') as f:json.dump(dict(time=time.time(),**data),f,indent=2)
def load(name):return json.loads((R/name).read_text())
def choose():
 while True:
  cards=[list(map(int,line.split(','))) for line in sp.check_output(['nvidia-smi','--query-gpu=index,memory.used,memory.total,memory.free','--format=csv,noheader,nounits'],text=True).splitlines()]
  gpu=min((g for g in cards if g[3]>=GPU_FREE_MIB),key=lambda g:g[1],default=None)
  with (R/'gpu355.jsonl').open('a') as f:print(json.dumps(dict(time=time.time(),cards=cards,selected=gpu,budget_counted=False,wait_seconds=0 if gpu else 1800)),file=f)
  if gpu:return str(gpu[0])
  time.sleep(1800)
def stage(name,script,args=(),gpu='',limit=None,extra=None):
 env=dict(os.environ,PYTHONPATH=str(C),TZ='Asia/Shanghai',CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=gpu,MUJOCO_EGL_DEVICE_ID=gpu,HF_HUB_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1',**(extra or {}))
 cmd=[sys.executable,'-u',str(C/script),*args]
 with (R/(name+'.log')).open('x') as out:
  start=time.monotonic();wall=time.time();p=sp.Popen(cmd,stdin=sp.DEVNULL,stdout=out,stderr=sp.STDOUT,env=env,start_new_session=True)
  record(name+'_identity.json',**identity(p.pid),command=cmd,physical=gpu,CUDA_VISIBLE_DEVICES=gpu,EGL=gpu,device='cuda:0' if gpu else 'stage managed',started=wall)
  expired=False
  try:p.wait(timeout=None if limit is None else max(0,limit-(time.monotonic()-start)))
  except sp.TimeoutExpired:
   expired=True;os.killpg(p.pid,signal.SIGTERM)
   try:p.wait(timeout=5)
   except sp.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
  elapsed=time.monotonic()-start
  expired=expired or (limit is not None and elapsed>=limit)
  record(name+'_exit.json',seconds=elapsed,exit_code=p.returncode,budget_stop=expired)
  if p.returncode or expired:raise RuntimeError(name)
  return elapsed
if __name__=='__main__':
 if sys.argv[1:]!=['--execute'] or not __debug__: sys.exit('requires --execute without -O')
 from eval_common import PANEL,panel_keys
 panel_keys(PANEL)
 lock=(R/'supervisor.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 assert sys.argv[1:]==['--execute'] and load('parent_verified.json')['strict']['ok'] and load('parent_verified.json')['checkpoint']==str(P)
 record('supervisor_identity.json',**identity(os.getpid()))
 code=1
 try:
  gpu=choose();used=stage('training','train355.py',['--execute'],gpu,TOTAL_SECONDS)
  stage('accept','verify_training.py');assert load('training_verified.json')['status']=='verified'
  context(R)
  record('budget.json',training_seconds=used,remaining=TOTAL_SECONDS-used)
  stage('testing','evaluate.py',extra={'REMAINING_SECONDS':str(TOTAL_SECONDS-used)})
  stage('reports','verify_results.py')
  assert load('verification.json')['status']=='verified';code=0
 except Exception:traceback.print_exc()
 finally:record('completion_notice.json',exit_code=code)
 sys.exit(code)
