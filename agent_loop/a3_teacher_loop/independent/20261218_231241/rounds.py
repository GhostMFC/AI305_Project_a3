import numpy as np

def ids(mask):return np.flatnonzero(mask).tolist()
def first(mask,start=0):
 a=ids(mask);return a[0]+start if a else None

def rounds(action,pos,contact,inside,columns,box,success=False):
 # 状态数组比动作多一个终止帧；步号一律为动作前，jump 使用动作后差分。
 pairs=[]; c=None; n=len(action)
 for t,g in enumerate(action[:,7]):
  if c is None and g<=.36:c=t
  elif c is not None and g>=.37:pairs.append((c,t));c=None
 if c is not None:pairs.append((c,None))
 out=[]; start=0
 for j,(c,r) in enumerate(pairs):
  stop=pairs[j+1][0] if j+1<len(pairs) else n
  end=stop if r is None else min(stop,r+21)
  pre=inside[c];post=inside[end];h=pos[c:end+1,:,2]-pos[0,:,2]>.04
  h[:,pre]=False; active=h&contact[c:end+1]; lift=[]; t0=None
  # 判定搬运要求持续抬升且同轮有夹指接触；中央饼干由两端夹紧，不要求每块碰指。
  if len(h)>=8:
   run=np.lib.stride_tricks.sliding_window_view(h,8,axis=0).all(-1)
   valid=np.lib.stride_tricks.sliding_window_view(active.any(1),8).sum(1)>=4
   run &= valid[:,None];lift=ids(run.any(0));t0=first(run.any(1),c)
  touch=first(contact[start:end+1,~pre].any(1),start)
  new=ids(post&~pre);lost=ids(pre&~post);stable=r is not None and ((end-r>=5 and np.all(inside[end-4:end+1]==post)) or (success and end==n))
  b=first(box[c:end+1,lift].any(1),c) if lift else None
  xy=pos[c:end+1,lift,:2] if lift else None
  trans=first(np.linalg.norm(xy-xy[0],axis=2).min(1)>.06,c) if lift else None
  out.append(dict(c=c,r=r,touch=touch,lift=t0,transport=trans,hit=b,held=lift,base=ids(pre),new=new,lost=lost,cols=columns[end].tolist(),jump=int(inside[r+1].sum()-inside[r].sum()) if r is not None else None,end=end,stable=bool(stable),before_ok=bool(c>=4 and np.all(inside[c-4:c+1]==pre)),net=int(post.sum())-int(pre.sum()),ok=bool(stable and not lost and len(new)==5 and new==lift and trans is not None)))
  start=(r+1 if r is not None else n)
 return out
