"""官方记录器的合成帧容量单元测试，不是学生轨迹、不计回合、不可用作训练。"""
from capture_plan import O,read,now,write
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np,cv2,json
from a3_dual_arm_sim.workflows.diagnostics import EpisodeDiagnostic
p=O/'capture_synthetic_capacity_12000';d=EpisodeDiagnostic(p);a=np.zeros((256,256,3),np.uint8);obs={'observation.images.'+k:a for k in ('front','left_wrist','right_wrist')}
for i in range(12000):
 a[0:12,0:12]=i%256;d.add_frame(obs,np.zeros(16),{'applied_action':np.zeros(16),'success':False})
d.close();counts={}
for f in p.glob('*.mp4'):
 c=cv2.VideoCapture(str(f));counts[f.name]=int(c.get(cv2.CAP_PROP_FRAME_COUNT));c.set(cv2.CAP_PROP_POS_FRAMES,11999);ok,x=c.read();assert ok and x.shape==a.shape;c.release()
assert len(counts)==3 and all(v==12000 for v in counts.values());assert [json.loads(line)['step'] for line in (p/'trace.jsonl').open()]==list(range(12000));assert read(p/'success_diagnostics.json')['steps']==12000
result=dict(time=now(),synthetic_capacity_only=True,not_rollout=True,frames=counts,trace_steps=12000,last_read=True);print(result);write(O/'capture_capacity.json',result)
