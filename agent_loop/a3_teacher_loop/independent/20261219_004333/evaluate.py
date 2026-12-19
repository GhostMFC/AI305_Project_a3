"""显式三模型独立评测入口。不会被导入自动执行；预算由调用者传入。"""
import argparse, json, os, signal, subprocess, sys, time, traceback
from pathlib import Path
from eval_common import *

class Runner:
 def __init__(self,root,budget_seconds): self.root=Path(root); self.budget=float(budget_seconds); self.active={}
 def used(self): return eval_seconds(self.root,[(x['start'],time.time()) for x in self.active.values()])
 def remaining(self): return self.budget-self.used()
 def require_budget(self):
  if self.remaining()<=0: raise RuntimeError('传入评测预算已耗尽')
 def terminate(self,item,reason):
  p=item['proc']
  if p.poll() is None:
   if not item.get('stop_sent'):
    try: os.killpg(p.pid,signal.SIGTERM)
    except ProcessLookupError: pass
   try: p.wait(timeout=5)
   except subprocess.TimeoutExpired: os.killpg(p.pid,signal.SIGKILL); p.wait()
  item['reason']=reason
 def launch(self,token,command,log,cwd,env,**extra):
  remain=self.remaining()
  if remain<=0: raise RuntimeError('传入评测预算已耗尽')
  h=Path(log).open('x',encoding='utf-8')
  item={'token':token,'start':time.time(),'command':command,'log':str(log),'timeout_seconds':min(EPISODE_TIMEOUT,remain),'gpu_mapping':{'cuda_visible_devices':env['CUDA_VISIBLE_DEVICES'],'mujoco_egl_device_id':env['MUJOCO_EGL_DEVICE_ID'],'program_device':'cuda:0'},**extra}
  append(self.root/'evaluation_resources.jsonl',{'event':'start',**item})
  try: p=subprocess.Popen(command,cwd=cwd,env=env,stdin=subprocess.DEVNULL,stdout=h,stderr=subprocess.STDOUT,start_new_session=True)
  except BaseException:
   h.close(); append(self.root/'evaluation_resources.jsonl',{'event':'finish','end':time.time(),'returncode':None,'reason':'spawn_failed',**item}); raise
  item.update(proc=p,handle=h,process=process_identity(p.pid)); self.active[token]=item
  append(self.root/'evaluation_resources.jsonl',{'event':'bind','token':token,'process':item['process']})
 def poll(self):
  out=[]
  # 到限时同时通知全部并发进程，避免串行等待。
  if self.active and self.remaining()<=0:
   for item in self.active.values():
    if item['proc'].poll() is None:
     try: os.killpg(item['proc'].pid,signal.SIGTERM); item['stop_sent']=True
     except ProcessLookupError: pass
  for token,item in list(self.active.items()):
   if self.remaining()<=0: self.terminate(item,'evaluation_budget_exhausted')
   elif time.time()-item['start']>=item['timeout_seconds']: self.terminate(item,'episode_timeout')
   p=item['proc']
   if p.poll() is None: continue
   item['handle'].close(); rec={k:v for k,v in item.items() if k not in ('proc','handle')}; rec.update(event='finish',end=time.time(),returncode=p.returncode)
   append(self.root/'evaluation_resources.jsonl',rec); del self.active[token]; out.append(rec)
  return out
 def stop(self,reason):
  for item in list(self.active.values()): self.terminate(item,reason)
  return self.poll()

def choose(root,stage):
 from a3_teacher.training_job import _gpu_inventory
 # 排队等待时间不进入 evaluation_resources，因此不计预算；每轮醒来都重查全部GPU。
 while True:
  inv=_gpu_inventory(subprocess.run); eligible=[g for g in inv if g['memory_total']-g['memory_used']>=GPU_FREE_MIB]
  if eligible:
   gpu=min(eligible,key=lambda g:(g['memory_used'],g['utilization'],g['index']))
   env=os.environ.copy(); env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=str(gpu['index']),MUJOCO_GL='egl',MUJOCO_EGL_DEVICE_ID=str(gpu['index']))
   append(Path(root)/'evaluation_gpu.jsonl',{'stage':stage,'at':now(),'inventory':inv,'gpu':gpu,'cuda_visible_devices':str(gpu['index']),'program_device':'cuda:0','mujoco_egl_device_id':str(gpu['index'])})
   return env
  append(Path(root)/'resource_wait.jsonl',{'stage':stage,'at':now(),'inventory':inv,'wait_seconds':1800,'budget_counted':False}); time.sleep(1800)

def classify(record):
 from a3_teacher.exam import _classify
 text=Path(record['log']).read_text(encoding='utf-8',errors='replace')
 valid,ep,reason,safe=_classify(record['returncode'],Path(record['report']),record['seed'],text[-800:],MAX_STEPS); ep=ep or {}; precision=None
 for line in text.splitlines():
  if line.startswith('{"evaluation_precision":'):
   try: precision=json.loads(line)['evaluation_precision']
   except Exception: pass
 if record.get('reason'): valid=False; reason=record['reason']
 if valid and not precision_ok(precision): valid=False; reason='缺少strict FP32专家/no-autocast证据'
 return {**record,'valid':valid,'validity_reason':reason,'evaluation_precision':precision,'safety_termination':safe,'success':bool(ep.get('success',False)),'steps':ep.get('steps',0),'cookies_in_target':ep.get('cookies_in_target',0),'wall_seconds':ep.get('wall_seconds')}

def reconcile(root):
 events=lines(Path(root)/'evaluation_resources.jsonl'); starts={e['token']:e for e in events if e.get('event')=='start'}; finishes={e['token']:e for e in events if e.get('event')=='finish'}; binds={e['token']:e for e in events if e.get('event')=='bind'}
 for token,start in starts.items():
  if token not in finishes:
   b=binds.get(token)
   if b and alive(b['process']): raise RuntimeError('旧在途评测仍存活，禁止重复启动: '+token)
   append(Path(root)/'evaluation_recovery.jsonl',{'at':now(),'token':token,'status':'needs_review','start':start,'binding':b}); raise RuntimeError('旧评测缺真实finish，须监督核对: '+token)
 for role in ROLES:
  ledger=Path(root)/f'screen_{role}.jsonl'; existing={x['token'] for x in lines(ledger)}
  for token,rec in finishes.items():
   if rec.get('kind')=='screen' and rec.get('role')==role and token not in existing: append(ledger,classify(rec))

def track(root,expected):
 pending=unfinished(root,expected)
 write(root/'unfinished.json',dict(count=len(pending),episodes=pending,updated=now()))

def run(root,budget_seconds):
 from a3_teacher.exam import ExamSpec,build_command
 root=Path(root); check_budget(root,budget_seconds); models,expected,plan=context(root); reconcile(root); runner=Runner(root,budget_seconds)
 identity={'models':models,'panel':PANEL,'heldout_plan':str(HELDOUT),'plan':plan,'steps':MAX_STEPS,'repeats':1,'retries':1,'inference_seed':'episode_seed','panel_mtime_ns':PANEL_MTIME_NS,'n_action_steps':N_ACTION_STEPS,'num_steps':NUM_STEPS,'workers':1,'max_concurrent':MAX_CONCURRENT,'timeout_seconds':EPISODE_TIMEOUT,'autocast':'no','strict_fp32_expert':True,'diagnostic_mode':'off','parent_reused':False,'budget_seconds':float(budget_seconds),'budget_semantics':'offline+screen process interval union; GPU queue wait excluded'}
 p=root/'evaluation_identity.json'
 if p.exists() and read(p)!=identity: raise ValueError('恢复评测身份/预算已变化；请新目录或保持同预算')
 if not p.exists(): write(p,identity)
 try:
  track(root,expected)
  for role,model in models.items():
   ok=[e for e in lines(root/'evaluation_resources.jsonl') if e.get('event')=='finish' and e.get('kind')=='offline' and e.get('role')==role and e.get('returncode')==0 and not e.get('reason')]
   if ok: out=Path(ok[-1]['output']); offline_summary(model,out,plan)
   else:
    runner.require_budget(); env=choose(root,'offline_'+role); token='offline_'+role+'_'+stamp(); out=root/(token+'.jsonl')
    cmd=[sys.executable,'-m','a3_teacher.offline_development','predict','--plan',str(HELDOUT),'--checkpoint',model,'--dataset-root',str(DS),'--num-steps','25','--sdpa','--output',str(out)]
    runner.launch(token,cmd,root/(token+'.log'),C,env,kind='offline',role=role,output=str(out))
    while runner.active:
     fin=runner.poll()
     if not fin: time.sleep(max(0,min(1,runner.remaining())))
    if fin[0]['returncode']!=0 or fin[0].get('reason'): raise RuntimeError('离线失败/预算终止')
   summary,by_task=offline_summary(model,out,plan); write(root/f'offline_{role}_complete.json',{'output':str(out),'summary':summary,'by_task':by_task})
  # Each scene runs once, inference seed equals environment seed.
  for role,model in models.items():
   ledger=root/f'screen_{role}.jsonl'; rows=lines(ledger); valid={}; attempts={}
   for row in rows:
    key=(row['task'],row['profile'],row['seed'],row['repeat'])
    if key not in expected or row['attempt'] not in (1,2): raise ValueError('额外闭环回合或超额补跑')
    if row['attempt']!=attempts.get(key,0)+1 or key in valid or row['role']!=role: raise ValueError('invalid attempt sequence')
    attempts[key]=row['attempt']
    if row['valid']:
     verify_row(row,model)
     if key in valid: raise ValueError('重复有效回合')
     valid[key]=row
   queue=sorted(k for k in expected-set(valid) if attempts.get(k,0)<2)
   env=None
   while queue or runner.active:
    if queue and env is None: runner.require_budget(); env=choose(root,'screen_'+role)
    while queue and len(runner.active)<MAX_CONCURRENT:
     task,profile,seed,repeat=key=queue.pop(0); attempt=attempts.get(key,0)+1
     if attempt>2: raise RuntimeError('无效补跑已耗尽: '+str(key))
     attempts[key]=attempt; folder=root/'screen'/role/task/profile/f'seed_{seed}_repeat{repeat}'; folder.mkdir(parents=True,exist_ok=True)
     report=folder/f'benchmark_attempt{attempt}.json'; log=folder/f'log_attempt{attempt}.txt'
     if report.exists() or log.exists(): raise RuntimeError('已有未核验回合文件，禁止覆盖')
     spec=ExamSpec(exam_id=role+'_'+task,model=model,task=task,profile=profile,seeds=PANEL[task][profile],max_steps=MAX_STEPS,output_root=folder,repo_root=REPO,python=sys.executable,dataset_root=str(DS),n_action_steps=N_ACTION_STEPS,num_steps=NUM_STEPS,gpu=env['CUDA_VISIBLE_DEVICES'],repeats=1,retries=1,timeout_seconds=EPISODE_TIMEOUT,diagnostic_mode='off')
     cmd=build_command(spec,seed,report,folder/'diagnostic',repeat)
     if len(cmd)<3 or cmd[2]!='a3_teacher.training_precision': raise RuntimeError('拒绝非strict FP32专家包装评测')
     token=f'{role}_{task}_{profile}_{seed}_{repeat}_{attempt}'
     runner.launch(token,cmd,log,REPO,env,kind='screen',role=role,task=task,profile=profile,seed=seed,inference_seed=seed,repeat=repeat,attempt=attempt,report=str(report))
    fin=runner.poll()
    for rec in fin:
     row=classify(rec); append(ledger,row); key=(row['task'],row['profile'],row['seed'],row['repeat'])
     if row['valid']: verify_row(row,model); valid[key]=row
     elif row.get('reason')=='evaluation_budget_exhausted': raise RuntimeError('传入评测预算耗尽')
     elif row['attempt']<2: queue.append(key)

    if fin: track(root,expected)
    if not fin and runner.active: time.sleep(max(0,min(1,runner.remaining())))
    if not runner.active: env=None  # 下一批阶段重新检查全部GPU。
   if set(valid)!=expected: continue
   write(root/f'screen_{role}_complete.json',{'rows':[valid[k] for k in sorted(valid)],'invalid_attempts':[r for r in lines(ledger) if not r['valid']]})
  if unfinished(root,expected): raise RuntimeError('unfinished screen episodes')
  runner.require_budget()
  write(root/'evaluation_complete.json',{'status':'complete','completed_at':now(),'models':models,'offline_per_model':80,'screen_per_model':len(expected),'screen_total':len(expected)*len(models),'offline_total':240,'offline_seconds':stage_seconds(root,'offline'),'screen_seconds':stage_seconds(root,'screen'),'evaluation_seconds':eval_seconds(root),'budget_seconds':float(budget_seconds)})
 finally:
  for rec in runner.stop('evaluation_interrupted'):
   if rec.get('kind')=='screen': append(root/f"screen_{rec['role']}.jsonl",classify(rec))
  track(root,expected)
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--run-root',type=Path,default=R); ap.add_argument('--budget-seconds',type=float,default=None,help='可选；未传时读取 REMAINING_SECONDS，再回退 run-root/budget.json 的 remaining')
 a=ap.parse_args(); a.run_root.mkdir(parents=True,exist_ok=True)
 budget_source='cli'
 if a.budget_seconds is None:
  raw=os.environ.get('REMAINING_SECONDS')
  if raw is not None:
   a.budget_seconds=float(raw); budget_source='env:REMAINING_SECONDS'
  else:
   budget_file=a.run_root/'budget.json'
   if not budget_file.exists(): raise ValueError('缺少评测预算：请传 --budget-seconds、设置 REMAINING_SECONDS，或提供 budget.json.remaining')
   budget=read(budget_file); a.budget_seconds=float(budget['remaining']); budget_source='budget.json.remaining'
 if not math.isfinite(a.budget_seconds) or a.budget_seconds<=0: raise ValueError('剩余评测预算必须为有限正秒数')
 os.environ.update(PYTHONPATH=str(C),OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',HF_HUB_OFFLINE='1',A3_SMOLVLA_SDPA='1')
 import fcntl
 lock=(a.run_root/'evaluation.lock').open('a'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 ident={**process_identity(os.getpid()),'started_at':now(),'budget_seconds':a.budget_seconds,'budget_source':budget_source}; append(a.run_root/'evaluation_process_history.jsonl',ident); write(a.run_root/'evaluation_process.json',ident)
 status='failed'; error=None
 try: run(a.run_root,a.budget_seconds); status='complete'
 except BaseException as e: error=f'{type(e).__name__}: {e}'; traceback.print_exc(); raise
 finally:
  receipt={'status':status,'error':error,'finished_at':now(),'process':ident}; append(a.run_root/'evaluation_exit_history.jsonl',receipt); write(a.run_root/'evaluation_exit.json',receipt)
if __name__=='__main__': main()
