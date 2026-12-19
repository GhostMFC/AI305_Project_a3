"""独立复核写盘数组、原始回执和逐时刻动作对应关系。"""
from capture_plan import *
import numpy as np,sys

def verify(t,s):
 f=O/f'{t}_{s}';m=read(f/'meta.json');n=m['steps'];reset=read(f/'reset.json');plan=read(O/'plan.json')
 assert m['verification']=='passed' and m['model']==str(MODEL) and m['inference_seed']==m['seed']==s and m['task']==t
 assert ident(reset['metadata'])==ident(plan['resets'][str(s)])
 data=dict(np.load(f/'steps.npz'));after=dict(np.load(f/'after.npz'));assert all(len(a)==n and np.isfinite(a).all() for a in data.values())
 assert data['raw'].shape==(n,8) and data['state'].shape==data['action'].shape==(n,16) and np.array_equal(data['raw'],data['requested'][:,:8])
 assert np.array_equal(data['last_action'][1:],data['action'][:-1]) and np.array_equal(after['last_action'],data['action'][-1])
 assert np.array_equal(data['chunk_start'],np.arange(n)//50*50) and np.array_equal(data['chunk'],np.arange(n)//50)
 assert np.array_equal(data['columns'].sum(1),data['in_box'].sum(1)) and np.array_equal(data['finger'].any(1),data['contact'])
 ev=[json.loads(line) for line in (f/'events.jsonl').open()];assert len(ev)==n and all(e['t']==j and e['after_ids']==np.flatnonzero(data['in_box_after'][j]).tolist() for j,e in enumerate(ev))
 for cam in ('front','left_wrist','right_wrist'):
  a=np.load(f/(cam+'.npy'),mmap_mode='r');assert a.shape==(n,256,256,3) and a.dtype==np.uint8 and np.all(a.reshape(n,-1).max(1)>0)
 return dict(folder=str(f),n=n,transitions=[(e['t'],e['transition'],e['after_ids']) for e in ev if e['transition']],diagnostic_cut=m['diagnostic_cut'],safety=bool(data['safety_after'].any()),success=m['score']['success'],contact_frames=int(data['contact'].any(1).sum()),box_contact_frames=int(data['box_contact'].any(1).sum()),final_columns=after['columns'].tolist(),final_ids=np.flatnonzero(after['in_box']).tolist(),raw_applied_max=float(np.max(np.abs(data['raw']-data['action'][:,:8]))),verified=True)
if __name__=='__main__':
 result=[verify(*x) for x in PLAN[:int(sys.argv[1])]];print(json.dumps(result));write(O/('capture_verify_'+now().replace(':','_')+'.json'),result)
