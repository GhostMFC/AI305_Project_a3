from capture_plan import *
import cv2,numpy as np,sys,av
R=O.parent;cv2.setNumThreads(1)
def make(p,t0,start,end,stem,steps):
 a,b=[np.load(p/(k+'.npy'),mmap_mode='r') for k in ['front','left_wrist']];end=min(end,len(a)+t0)
 def frame(i):
  assert 0<=i-t0<len(a)
  z=np.vstack([np.zeros((26,512,3),np.uint8),np.hstack([a[i-t0],b[i-t0]])]);cv2.putText(z,f'{stem}   before {i}    front | left',(6,18),0,.48,(250,250,250),1,cv2.LINE_AA);return z
 if steps:
  assert len(steps)%2==0;cv2.imwrite(str(R/(stem+'.jpg')),np.vstack([np.hstack([frame(i),frame(j)]) for i,j in zip(steps[::2],steps[1::2])])[:,:,::-1]);write(R/(stem+'.json'),steps)
 if end>start:
  with av.open(str(R/(stem+'.mp4')),'w') as out:
   s=out.add_stream('libx264',rate=20);s.width=512;s.height=282;s.pix_fmt='yuv420p';s.thread_count=2
   for i in range(start,end):
    for x in s.encode(av.VideoFrame.from_ndarray(frame(i),format='rgb24')):out.mux(x)
   for x in s.encode():out.mux(x)
  print(stem,start,end)
if __name__=='__main__':
 key,stem=sys.argv[1:3];start,end,*steps=map(int,sys.argv[3:]);assert not any((R/(stem+x)).exists() for x in ['.mp4','.jpg','.json'])
 if key.isdigit():
  task,seed=PLAN[int(key)];p=O/f'{task}_{seed}';t0=0
 else:p=R/key;t0=read(p/'receipt.json')['cut']
 make(p,t0,start,end,stem,steps)
