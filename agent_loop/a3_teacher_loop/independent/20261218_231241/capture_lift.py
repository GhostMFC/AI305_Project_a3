"""描述持续抬升窗口，不以单帧高度代替抓取或诊断结论。"""
from capture_plan import *
from itertools import groupby
import numpy as np,sys

def screen(task,seed):
 folder=O/f'{task}_{seed}';a=dict(np.load(folder/'steps.npz'));groups=[]
 # 只找与双指至少各有一处接触同时发生的高位窗口，端点 ID 另列。
 high=a['cookie_pos'][:,:,2]>.81;both=a['finger'].any(2).all(1)
 for ids,ix in groupby(range(len(high)),lambda i:tuple(np.flatnonzero(high[i]).tolist())):
  ix=list(ix)
  if not ids or len(ix)<3:continue
  j=ix[len(ix)//2];groups.append(dict(start=ix[0],end=ix[-1],high=ids,bilateral=int(both[ix].sum()),mid=j,contacts=np.flatnonzero(a['contact'][j]).tolist(),delivered=np.flatnonzero(a['in_box'][j]).tolist()))
 return dict(task=task,seed=seed,windows=groups)
if __name__=='__main__':
 results=[screen(*x) for x in PLAN[:int(sys.argv[1])]];print(json.dumps(results));write(O/('capture_lift_'+now().replace(':','_')+'.json'),results)
