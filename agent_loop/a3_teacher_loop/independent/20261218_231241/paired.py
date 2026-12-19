"""以每个父回合为单位对拍恢复段，检查后段重复与首次接触的局部偏差。"""
from capture_plan import *
from rounds import ids
import numpy as np,sys
R=O.parent
for i in map(int,sys.argv[1:]):
 task,s=PLAN[i];key=f'{task}_{s}';parent=O/key;points=read(R/f'points{i}.json');k=len(points['near'][1])//5
 def state(p,f,t):
  d=dict(np.load(p/f));pos=d['cookie_pos'][t];contacts=ids(d['contact'][t]);eef=d['eef'][t,:3];r=d['last_action'][t]
  return dict(step=t,contacts=contacts,eef=eeF(eef),grip=float(r[7]),column=d['columns'][t].tolist())
 def eeF(v):return np.round(v*1000,3).tolist()
 event=next(x for x in read(R/f'scan{i}.json') if len(x['base'])==k*5);base=state(parent,'steps.npz',event['touch']);out={'student':base};labels=[]
 for side in ['near','far']:
  p=R/f'dev_{key}_{side}';r=read(p/'receipt.json');assert r['success'];x=r['rounds'][k];t=x['touch'];a=state(p,'physics.npz',t);a['delta_mm']=eeF((np.array(a['eef'])-base['eef'])/1000);out[side]=a
  d=dict(np.load(p/'physics.npz'));c=r['cut'];a['hold_delta']=float(d['last_action'][c+1,7]-d['last_action'][c,7]);a['step1_rad']=max(r['first_delta'][:7]);a['last_batch']=next((t for t,name in reversed(r['phases']) if name=='SELECT_COOKIE'),None)
  if a['last_batch'] is not None:labels.append(d['last_action'][a['last_batch']+1:,:8])
  a['progress']=[]
  for e in r['rounds']:
   h=e['held'];t=e['end'];xyz=d['cookie_pos'][t,h];w,xq,yq,zq=d['box_quat'][t];axis=np.array([2*(xq*yq-zq*w),1-2*(xq*xq+zq*zq),2*(yq*zq+xq*w)]);yy=(xyz-d['box_pos'][t])@axis
   a['progress'].append([t,e['cols'],eeF(np.sort(yy))])
 if len(labels)==2:
  m=min(map(len,labels));diff=abs(labels[0][:m]-labels[1][:m]);out['similarity']=dict(n=m,mae=float(diff.mean()),within_01=int((diff.max(1)<.01).sum()))
 print(out);write(R/f'pair{i}.json',out)
