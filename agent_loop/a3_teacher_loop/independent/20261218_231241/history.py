from pathlib import Path
import os,json,numpy as np
R=Path(os.environ['R']); old=R.parent/'20261218_223216'
# 只分析历史统计，不将保留场景送入训练。
out=[]
for j,z in enumerate(json.loads((old/'events.json').read_text())):
 f=Path(z['path']); events=z['events']; end=next(x['r'] for x in events if x['hold']>=10) if not z['success'] else events[-1]['r']
 rows=[json.loads(l)['after'] for _,l in zip(range(end+21),f.open())];xyz=np.array([a['cookie_positions'] for a in rows]);ids=np.array([a['cookies_in_target_mask'] for a in rows]); rounds=[]
 for e in events:
  c,r=e['c'],e['r']
  if r>end:break
  b=min(r+len(e['post']),len(rows));h=xyz[c:r,:,2]-xyz[0,:,2]>.04
  sustain=np.where(np.any(np.lib.stride_tricks.sliding_window_view(h,8,axis=0).all(-1),axis=0))[0].tolist() if len(h)>=8 else []
  rounds.append(dict(c=c,r=r,jump=e['jump'],base=e['base'],net=e['net'],stable=e['stable'],ids=np.where(ids[b-1])[0].tolist(),lost=np.where(ids[c-1]&~ids[b-1])[0].tolist(),lift=sustain,terminal=rows[b-1]['success']))
 print(j,rounds);out.append(dict(path=str(f),rounds=rounds,success=z['success'],final=z['final']))
with (R/'history.json').open('x') as w:json.dump(out,w,indent=1)
