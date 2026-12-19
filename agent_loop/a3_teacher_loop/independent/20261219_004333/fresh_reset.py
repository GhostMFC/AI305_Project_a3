# 每次评测都是独立进程，故每个 seed 使用新环境，保留原面板与全部重置差异。
import json,numpy as np
from freeze import R,read,make_cookie_benchmark,save
p=read(R/'panel_manifest.json');out={};diff={}
for g in p['groups']:
 t,d=g['task'],g['profile'];o=g['options'];cfg=o['randomization_settings']
 for s in g['draw_order']:
  b=make_cookie_benchmark(task=t,protocol='course-v1',profile=d,first_grasp=g['first_grasp'],source_column=cfg['source_column'],randomization_settings=cfg,max_steps=1700,render=False)
  env=b.create_env(render_cameras=False)
  try:
   obs,info=env.reset(seed=s,options=dict(o,appearance_seed=s));assert info['seed']==s and not info['success'] and not obs['safety_stop'] and np.isfinite(env.data.qpos).all()
   a=g['candidates'][str(s)];key=f'{t}|{d}|{s}';v=out[key]=json.loads(json.dumps(env.randomization_metadata,allow_nan=False));diff[key]=[k for k in a if a[k]!=v[k]]
  finally:env.close()
print({tuple(k) for k in diff.values()},flush=True)
assert len(out)==60
for row in map(json.loads,(R/'screen_parent.jsonl').open()):
 if row['valid']:
  key='|'.join(str(row[k]) for k in ('task','profile','seed'));v=read(__import__('pathlib').Path(row['report']))['episodes'][0]['randomization'];assert all(v[k]==val for k,val in out[key].items()),(key,[k for k in out[key] if v.get(k)!=out[key][k]])
save('fresh_reset.json',dict(scenes=out,differences=diff));print('已匹配全部既有有效回合')
