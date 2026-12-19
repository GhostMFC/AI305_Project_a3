"""先固定独立开发池顺序，再做无相机重置与隔离核验。"""
from pathlib import Path
import os,json,datetime,zoneinfo
R=Path('/data/PROJECT/runs/independent'); O=R/'20261218_231241/capture'; B=R/'20261218_005006'
MODEL=B/'train/checkpoints/043691/pretrained_model'
PLAN=[(t,83124100+i) for i,t in enumerate(['2x10','2x5','2x10','2x10','2x10','2x10'])]
KEYS=('source_bin_position','target_bin_position','target_bin_quaternion','cookie_positions','cookie_quaternions')
def now():return datetime.datetime.now(zoneinfo.ZoneInfo('Asia/Shanghai')).isoformat()
def read(p):return json.loads(p.read_text())
def write(p,v):
 with p.open('x') as f:json.dump(v,f,ensure_ascii=False,indent=2,default=str,allow_nan=False)
def ident(x):return json.dumps([x[k] for k in KEYS])
def bench(task):
 from a3_dual_arm_sim.workflows.benchmark_cookie_batch_cli import make_cookie_benchmark,load_randomization_config,load_cookie_2x10_settings
 cfg,first=load_cookie_2x10_settings(None) if task=='2x10' else (load_randomization_config(None),None);cfg['profile']='basic'
 return make_cookie_benchmark(task=task,protocol='course-v1',profile='basic',first_grasp=first,source_column=cfg['source_column'],randomization_settings=cfg,max_steps=12000 if task=='2x10' else 6000,render=False)
if __name__=='__main__':
 os.environ.update(CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='2');import numpy as np,a3_dual_arm_sim
 assert __debug__ and read(B/'training_verified.json')['status']=='verified' and read(MODEL/'a3_training_precision.json')['fp32_expert']
 m=read(B/'manifest.json');assert len(m['selected_episodes'])==940
 blocked=set(range(10))|set(range(22000,25000))|set(range(210000,210105))|set(range(910000,910540))|{13000}; train=set();hold=set();scenes=set();sources={};panels={}
 for f in R.glob('*/panel_manifest.json'):
  panel=read(f);seeds={s for d in panel['panel'].values() for a in d.values() for s in a};blocked.update(seeds);panels[str(f)]=len(seeds)
  for g in panel.get('groups',[]):
   for s,x in g.get('candidates',{}).items():
    blocked.add(int(s))
    if all(k in x for k in KEYS):scenes.add(ident(x))
 for v in m['source_offsets']:
  p=Path(v['path']);full=n=0
  for line in (p/'a3_episode_metadata.jsonl').open():
   row=json.loads(line);x=row['randomization'];train.add(row['seed']);n+=1
   if all(k in x for k in KEYS):scenes.add(ident(x));full+=1
  if (p/'collection_manifest.json').exists():hold.update(read(p/'collection_manifest.json').get('holdout_seeds',[]))
  sources[str(p)]=[n,full]
 assert {x['seed'] for x in m['selected_episodes']}<=train
 assert not {s for _,s in PLAN}&(blocked|train|hold)
 report=dict(time=now(),plan=PLAN,profile='basic',model=str(MODEL.resolve()),sim=a3_dual_arm_sim.__file__,panels=panels,sources_total_full=sources,unique_train=len(train),holdout=sorted(hold),unique_full_before=len(scenes),excluded=['0-9','13000','22000-24999','210000-210104','910000-910539'],resets={})
 for t,s in PLAN:
  b=bench(t);e=b.create_env(render_cameras=False)
  try:
   opts=dict(randomize_cookies=b.randomize_cookies,randomize_boxes=b.randomize_boxes,randomize_source_bin=b.randomize_boxes,randomize_target_bin=b.randomize_boxes,source_bin_noise_m=b.source_bin_noise_m,target_bin_noise_m=b.target_bin_noise_m,target_bin_yaw_noise_rad=b.target_bin_yaw_noise_rad,randomization_profile=b.profile,randomization_settings=b.randomization_settings,appearance_seed=s)
   obs,info=e.reset(seed=s,options=opts);meta=e.randomization_metadata;key=ident(meta);assert key not in scenes and info['seed']==s and not info['cookies_in_target'] and not obs['safety_stop'];scenes.add(key);report['resets'][s]=meta
   print(t,s,len(e._cookie_bodies),b.max_steps,e.config.horizon,b._episode_task(None,s),e.last_applied_action.shape,info.keys() if s==PLAN[0][1] else '')
  finally:e.close()
 print(str(report)[:1700]);O.mkdir(parents=True,exist_ok=True);write(O/'plan.json',report)
