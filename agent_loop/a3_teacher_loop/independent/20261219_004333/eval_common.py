"""三模型限定评测公共逻辑；仅供显式评测/核验入口调用。"""
from __future__ import annotations
import json, math, os
from datetime import datetime
from pathlib import Path

from a3_teacher.train_contract import R,P,M as MID_STEP,T as FINAL_STEP
from collections import Counter
from zoneinfo import ZoneInfo
SHANGHAI=ZoneInfo("Asia/Shanghai")
TOTAL_SECONDS=86400
C=Path(__file__).resolve().parent
REPO=Path('/home/USER/TEAM/projects/AgentProject/AI305_Project_a3/a3_dual_arm_sim-main')
DS=Path('/data/PROJECT/datasets/a3-cookie-multi-tasks')
HELDOUT=Path('/data/PROJECT/runs/agent_loop/offline_heldout_20261212_180200/offline_plan_S1-A.json')
ROLES=('parent','midpoint','final')
PANEL_BYTES=(R/'panel_manifest.json').read_bytes()
PANEL_MANIFEST=json.loads(PANEL_BYTES)
PANEL=PANEL_MANIFEST['panel']
PANEL_MTIME_NS=(R/'panel_manifest.json').stat().st_mtime_ns
COUNTS={'basic':10,'medium':10,'advanced':10}
MAX_STEPS=1700
if PANEL_MANIFEST.get('protocol')!='course-v1' or PANEL_MANIFEST.get('max_steps')!=MAX_STEPS: raise ValueError('panel protocol or horizon')
def panel_keys(panel):
 if set(panel)!={'2x5','2x10'}: raise ValueError('panel tasks')
 keys=set()
 for task,groups in panel.items():
  if set(groups)!=set(COUNTS): raise ValueError('panel profiles')
  for profile,seeds in groups.items():
   if not isinstance(seeds,list) or len(seeds)!=COUNTS[profile] or any(type(x)!=int for x in seeds): raise ValueError('panel counts/types')
   if seeds!=list(range(10)): raise ValueError('默认面板各组必须为 seed 0–9')
   keys.update((task,profile,x,1) for x in seeds)
 if len(keys)!=60: raise ValueError('需要60个不同的任务、难度、环境seed组合')
 return keys
N_ACTION_STEPS=50
NUM_STEPS=25
WORKERS=1
MAX_CONCURRENT=3
EPISODE_TIMEOUT=4800
GPU_FREE_MIB=20480

def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def now(): return datetime.now(SHANGHAI).isoformat()
def stamp(): return datetime.now(SHANGHAI).strftime('%Y%m%d_%H%M%S_%f')
def write(p,v):
 p=Path(p); p.parent.mkdir(parents=True,exist_ok=True); q=p.with_name(p.name+'.tmp')
 q.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8'); q.replace(p)
def append(p,v):
 p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('a',encoding='utf-8') as f:
  f.write(json.dumps(v,ensure_ascii=False,allow_nan=False)+'\n'); f.flush(); os.fsync(f.fileno())
def lines(p):
 p=Path(p)
 return [json.loads(x) for x in p.read_text(encoding='utf-8').splitlines() if x.strip()] if p.exists() else []
def epoch(v): return float(v) if isinstance(v,(int,float)) else datetime.fromisoformat(v.replace('Z','+00:00')).timestamp()
def union_seconds(intervals):
 spans=sorted((epoch(a),epoch(b)) for a,b in intervals); total=0.; end=-math.inf
 for a,b in spans:
  if b<a: raise ValueError('墙钟区间结束早于开始')
  total+=max(0,b-max(a,end)); end=max(end,b)
 return total

def process_identity(pid):
 s=Path(f'/proc/{pid}/stat').read_text().split(') ',1)[1].split()
 return {'pid':pid,'pid_identity':s[19],'boot_id':Path('/proc/sys/kernel/random/boot_id').read_text().strip()}
def alive(identity):
 try: return process_identity(identity['pid'])=={k:identity[k] for k in ('pid','pid_identity','boot_id')}
 except (OSError,KeyError): return False

def _checkpoint_from_verified(verified,step):
 cps=verified.get('checkpoints')
 if isinstance(cps,dict): item=cps.get(str(step),cps.get(f'{step:06d}'))
 else:
  matches=[x for x in (cps or []) if int(x.get('step',-1))==step]
  item=matches[0] if len(matches)==1 else None
 if item is None: raise ValueError(f'training_verified 缺少唯一 checkpoint step={step}')
 value=item.get('checkpoint',item.get('path',item)) if isinstance(item,dict) else item
 p=Path(value)
 if p.name!='pretrained_model': p=p/'pretrained_model'
 if p.parent.name!=f'{step:06d}': raise ValueError(f'checkpoint 路径步数不一致: {p}')
 return str(p)

def context(root=R):
 root=Path(root)
 parent=read(root/'parent_verified.json')
 if not parent.get('checkpoint'): raise ValueError('parent_verified 缺 checkpoint')
 tv=read(root/'training_verified.json')
 if tv.get('status') not in ('verified','complete','completed'): raise ValueError('训练尚未验收')
 midpoint=_checkpoint_from_verified(tv,MID_STEP)
 final=_checkpoint_from_verified(tv,FINAL_STEP)
 contract=read(root/'train_contract.json')
 if root.resolve()!=R.resolve() or parent['checkpoint']!=str(P) or contract['panel_mtime_ns']!=PANEL_MTIME_NS or tv['seed']!=1141919 or contract['save_steps']!=[MID_STEP,FINAL_STEP] or (tv['midpoint'],tv['updates'])!=(MID_STEP,FINAL_STEP): raise ValueError('training/panel mismatch')
 final_dir='train_resume' if (root/'train_resume').exists() else 'train'
 if any(Path(model)!=root/folder/'checkpoints'/f'{step:06d}'/'pretrained_model' for folder,step,model in (('train',MID_STEP,midpoint),(final_dir,FINAL_STEP,final))): raise ValueError('保存点不属于本轮')
 models={'parent':str(P),'midpoint':midpoint,'final':final}
 plan=read(HELDOUT)
 starts=[x for s in plan['sources'] for x in s['starts']]
 seeds=set(range(210000,210005))|set(range(210100,210105))
 if Counter(x['environment_seed'] for x in starts)!=Counter({s:8 for s in seeds}) or len({x['sample_id'] for x in starts})!=80: raise ValueError('冻结离线计划必须为保留10集各8起点')
 expected=panel_keys(PANEL)
 return models,expected,plan

def check_budget(root,budget):
 # 恢复时仍使用原额度，已运行区间由账本统一扣除。
 b=read(root/'budget.json'); used=float(b['training_seconds'])
 if not 0<used<TOTAL_SECONDS or not 0<budget<=b['remaining']<=TOTAL_SECONDS-used: raise ValueError('训练和评测累计预算不符')
 return used

def precision_ok(value):
 return isinstance(value,dict) and value.get('autocast')=='no' and value.get('expert_projection_dtypes')=={'torch.float32':155}

def verify_row(row,model):
 from a3_teacher.exam import _classify
 if not row.get('valid') or row.get('returncode')!=0: raise ValueError('无效/非零退出记录不能计分')
 report=Path(row['report']); log=Path(row['log'])
 valid,ep,reason,safe=_classify(row['returncode'],report,row['seed'],'',MAX_STEPS)
 if not valid: raise ValueError(reason)
 for k in ('seed','steps','success','cookies_in_target'):
  if ep.get(k,0)!=row.get(k): raise ValueError('原始报告不一致: '+k)
 if safe!=row['safety_termination']: raise ValueError('安全终止不一致')
 raw=read(report); run=raw['run']; inf=row['seed']
 if row['repeat']!=1 or row['inference_seed']!=inf: raise ValueError('inference seed')
 required={'task':row['task'],'profile':row['profile'],'protocol':'course-v1','policy':'smolvla:'+model,'episodes':1,'seed_start':row['seed'],'max_steps':MAX_STEPS,'workers':WORKERS,'n_action_steps':N_ACTION_STEPS,'num_steps':NUM_STEPS,'inference_seed':inf,'diagnostic_dir':None}
 if any(run.get(k)!=v for k,v in required.items()): raise ValueError('原始报告运行协议不一致')
 rand=ep['randomization']
 if any(rand.get(k)!=v for k,v in {'profile':row['profile'],'protocol':'course-v1','seed':row['seed']}.items()): raise ValueError('场景随机化身份不一致')
 # 同一个整数 seed 出现在六组，必须回查对应任务和难度的冻结初态。
 group,=[g for g in PANEL_MANIFEST['groups'] if (g['task'],g['profile'])==(row['task'],row['profile'])]
 # 与实际 CLI 一致，每个回合独立创建环境。严格核对初态而非放宽精度。
 key='|'.join(str(row[k]) for k in ('task','profile','seed'))
 scene=read(R/'fresh_reset.json')['scenes'][key]
 if rand['reset_options']!=dict(group['options'],appearance_seed=inf): raise ValueError('重置配置不一致')
 for k in ('source_bin_position','target_bin_position','target_bin_quaternion','cookie_positions','cookie_quaternions'):
  if rand[k]!=scene[k]: raise ValueError('独立环境重置不一致: '+key+' '+k)
 if rand['reset_options']['appearance_seed']!=inf: raise ValueError('外观seed不一致')
 mapping=row['gpu_mapping']
 if mapping['cuda_visible_devices']!=mapping['mujoco_egl_device_id'] or mapping['program_device']!='cuda:0': raise ValueError('GPU映射不一致')
 cmd=row['command']; arg=lambda k:cmd[cmd.index(k)+1]
 required_args={'--checkpoint':model,'--policy':'smolvla:'+model,'--protocol':'course-v1','--workers':'1','--episodes':'1','--max-steps':str(MAX_STEPS),'--n-action-steps':'50','--num-steps':'25','--task':row['task'],'--profile':row['profile'],'--seed-start':str(row['seed']),'--inference-seed':str(inf),'--output':str(report)}
 if any(k not in cmd or arg(k)!=v for k,v in required_args.items()): raise ValueError('评测命令不一致')
 if '--diagnostic-dir' in cmd or any('video' in x.lower() for x in cmd): raise ValueError('独立评测禁止诊断录像')
 actual=[]
 for text in log.read_text(encoding='utf-8',errors='replace').splitlines():
  if text.startswith('{"evaluation_precision":'):
   try: actual.append(json.loads(text)['evaluation_precision'])
   except Exception: pass
 if not actual or actual[-1]!=row.get('evaluation_precision') or not precision_ok(actual[-1]): raise ValueError('strict FP32专家/no-autocast证据无效')
 return row

def offline_summary(model,path,plan):
 from a3_teacher.offline_development import summarize
 path=Path(path); meta=read(str(path)+'.meta.json'); rows=lines(path)
 if meta.get('sample_count')!=80 or len(rows)!=80 or meta.get('checkpoint')!=model or meta.get('num_steps')!=25 or not precision_ok(meta.get('precision')) or meta.get('plan')!=str(HELDOUT) or not meta.get('sdpa'): raise ValueError('离线身份/精度不一致')
 expected={x['sample_id']:x for s in plan['sources'] for x in s['starts']}
 if len(expected)!=80 or {r['sample_id'] for r in rows}!=set(expected) or len({r['sample_id'] for r in rows})!=80: raise ValueError('离线起点覆盖异常')
 if any(len(r[k])!=50 or any(len(st)!=8 or not all(math.isfinite(v) for v in st) for st in r[k]) for r in rows for k in ('prediction','target')): raise ValueError('离线预测/目标必须有限50x8')
 if any(any(r.get(k)!=expected[r['sample_id']].get(k) for k in ('episode','index','noise_seed','environment_seed')) for r in rows): raise ValueError('离线起点/noise身份不一致')
 by_task={}
 for task in ('2x5','2x10'):
  src=[s for s in plan['sources'] if task in s['path']]
  ids={x['sample_id'] for s in src for x in s['starts']}
  by_task[task]=summarize({**plan,'sources':src},[r for r in rows if r['sample_id'] in ids])
 if any(v.get('metric_scope')!='teacher_forced_episode_macro' for v in [summarize(plan,rows),*by_task.values()]): raise ValueError('离线指标必须episode-macro')
 return summarize(plan,rows),by_task

def metrics(rows,task):
 rr=[r for r in rows if r['task']==task]; n=len(rr); target=10 if task=='2x5' else 20
 return {'episodes':n,'success_rate':sum(bool(r['success']) and not r['safety_termination'] for r in rr)/n,'successes':sum(bool(r['success']) and not r['safety_termination'] for r in rr),'mean_cookies':sum(r['cookies_in_target'] for r in rr)/n,'mean_fraction':sum(r['cookies_in_target']/target for r in rr)/n,'safety_terminations':sum(bool(r['safety_termination']) for r in rr)}

def eval_seconds(root,live=()):
 spans=[]
 for e in lines(Path(root)/'evaluation_resources.jsonl'):
  if e.get('event')=='finish' and e.get('start') is not None and e.get('end') is not None: spans.append((e['start'],e['end']))
 spans.extend(live)
 return union_seconds(spans)

def stage_seconds(root,kind):
 return union_seconds([(e['start'],e['end']) for e in lines(Path(root)/'evaluation_resources.jsonl') if e.get('event')=='finish' and e.get('kind')==kind])

def unfinished(root,expected):
 pending=[]
 for role in ROLES:
  records={}
  for row in lines(root/f'screen_{role}.jsonl'):
   key=(row['task'],row['profile'],row['seed'],row['repeat'])
   records[key]=row
  for key in sorted(expected):
   last=records.get(key,{})
   if not last.get('valid'):
    n=last.get('attempt',0)
    pending.append(dict(role=role,task=key[0],profile=key[1],seed=key[2],attempts=n,exhausted=n==2,reason=last.get('validity_reason','pending')))
 return pending
