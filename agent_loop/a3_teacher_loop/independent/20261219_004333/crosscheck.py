"""用去重原表独立重放抽取顺序，并校验原动作复算回执。"""
import csv,json,random
from pathlib import Path
from collections import Counter
R=Path('/data/PROJECT/runs/independent/20261219_004333')
def load(name):return json.loads((R/name).read_text())
with Path(__file__).with_name('usable_20261217_141505.csv').open(encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
assert len(rows)==2107
rng=random.Random(123); chosen=[]
for t in ['2x5','2x10']:
 for d in ['basic','medium','advanced']:
  pool=[x for x in rows if x['task']==t and x['profile']==d and (t=='2x5' or x['evidence'] in ('grasp_reports','lift_intervals'))]
  group=[]
  for preferred in [True,False]:
   part=sorted((x for x in pool if x['source_path'].endswith('/course_v1_standard600_home_improved_fixed5_left8')==preferred),key=lambda x:(x['source_path'],int(x['episode_id'])))
   k=min(len(part),128-len(group))
   if k:group.extend(rng.sample(part,k))
  assert len(group)==128
  chosen+=group
  print(t,d,len(pool),sum(int(x['frames'])-49 for x in group),Counter(x['evidence'] for x in group))
m=load('manifest.json');a=load('raw_audit.json');s=load('sampling_check.json')
for x,y in zip(chosen,m['selected_episodes'],strict=True):
 assert (x['source_path'],int(x['episode_id']),int(x['seed']),int(x['frames']),x['task'],x['profile'])==(y['source_path'],y['dataset_episode_id'],y['seed'],y['length'],y['task'],y['profile'])
assert s['unique_coverage']==s['task_consumption']==a['totals'] and s['status']=='passed'
assert a['expected']==s['phase_consumed'] and set(a['weights'].values())=={1}
print('通过',s['contract'],a['coverage'],a['natural'])
