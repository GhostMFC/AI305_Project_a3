from capture_plan import *
from rounds import *
import sys,cv2
for idx in map(int,sys.argv[1:]):
 kind,s=PLAN[idx];p=O/f'{kind}_{s}';d=dict(np.load(p/'steps.npz'));a=dict(np.load(p/'after.npz'));score=read(p/'meta.json')['score'];n=len(d['action'])
 rr=rounds(d['action'],*[np.concatenate([d[k],a[k][None]]) for k in ['cookie_pos','contact','in_box','columns','box_contact']],score['success']);print(idx,n,score['success'],rr)
 f=O.parent/f'scan{idx}.json';
 if not f.exists():write(f,rr)
 for e in rr:
  if e['ok']:continue
  c=e['c'];r=e['r'] or n-1;held=e['held'];print('finger_totals',d['finger'].sum((0,2)), 'box',d['box_contact'].sum())
  for t in range(max(0,c-60),min(n,r+6),10):
   xyz=d['cookie_pos'][t];z=xyz[:,2]-d['cookie_pos'][0,:,2];h=ids(z>.03);q=(xyz[held].mean(0)-d['box_pos'][t]) if held else [0,0,0]
   print(t,round(d['action'][t,7],3),ids(d['contact'][t]),h,np.rint(np.array(q)*1000).astype(int),d['grip_box'][t])
  break
