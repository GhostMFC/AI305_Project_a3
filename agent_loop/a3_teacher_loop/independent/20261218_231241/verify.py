"""独立复核全程搬运：不从计划或控制器 DONE 推断成功。"""
import sys,numpy as np
from capture_plan import O,read,write
from rounds import ids
R=O.parent
for name in sys.argv[1:]:
 p=R/name;r=read(p/'receipt.json');d=dict(np.load(p/'physics.npz'));cut=r['cut'];a=d['last_action'][1:];n=len(a);count=4 if r['task']=='2x10' else 2
 assert not d['safety'].any() and r['replay'] and r['takeover'] and r['init_error']==0 and r['success']
 assert len(r['rounds'])==count
 done=[];events=[];cap=5*count//2
 for j,x in enumerate(r['rounds']):
  c=x['c'];h=x['held'];t=x['lift'];u=x['transport'];b=x['hit'];end=x['end'];release=x['r']
  assert x['base']==sorted(done) and x['before_ok'] and h==x['new'] and len(h)==5 and not x['lost']
  assert c<t<=u<b<=end and (release is not None or (j==count-1 and d['hold'][-1]>=5))
  assert d['in_box'][c:end+1,done].all()
  # 核对五块从源端同升、运输到触盒，不以单帧高度判定握持。
  pos=d['cookie_pos'][:,h];height=pos[:,:,2]-pos[0,:,2];span=np.linalg.norm(pos[t:b]-pos[t:b].mean(1,keepdims=True),axis=-1).max()
  grip=d['finger'][t:u+1,:,h].any(-1).all(1);assert grip.mean()>.8 and span<.04
  assert (height[t:u+1]>.035).all()
  free=np.where(~d['contact'][b:end+1,h].any(-1))[0];assert free.size and not d['contact'][end,h].any(),(end,free)
  done+=h;assert ids(d['in_box'][end])==sorted(done) and x['cols']==[min(cap,len(done)),max(0,len(done)-cap)]
  events.append(dict(ids=h,transport=u,hit=b,free=b+int(free[0]),end=end,dual_ratio=float(grip.mean()),max_radius_m=float(span),hold=int(d['hold'][end])))
 assert d['hold'][-1]>=5 and np.max(abs(np.diff(a[cut-1:,:7],axis=0)))<=.050001 and r['right_drift']<1e-6
 if r['export']:
  assert np.array_equal(np.load(p/'action.npy'),a[cut:]) and np.array_equal(np.load(p/'state.npy'),d['state'][cut:-1]); assert max(r['frame_mae'].values())<1
  assert not r['protected'] and r['L']>=50
 boundary=next((i for i,s in r['phases'] if s=='SELECT_COOKIE' and i>cut),n)
 report=dict(branch=name,events=events,recovery=[cut,boundary],ordinary=[boundary,n],export=r['export'],checked=True);write(p/'audit.json',report);print(report)
