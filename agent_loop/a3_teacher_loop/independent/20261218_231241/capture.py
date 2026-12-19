"""单进程、只读检查点、无专家干预。每次调用仅执行指定的连续开发序号。"""
from capture_plan import *
import subprocess,sys,shutil,traceback,importlib.util,socket
C=Path(__file__).resolve().parent
CAMS=('front','left_wrist','right_wrist')
def log(v):print(now(),v,flush=True)
def probe(e,obs):
 m,d=e.model,e.data;ids=list(e._cookie_bodies);cookie={int(i):k for k,i in enumerate(ids)};n=len(ids)
 finger=np.zeros((2,n),bool);box=np.zeros(n,bool);pairs=[];gripbox=False
 for a,b in d.contact.geom:
  x,y=(int(m.geom_bodyid[i]) for i in (a,b));g,h=m.geom(int(a)).name,m.geom(int(b)).name
  if g.startswith(('L_','target_bin')) or h.startswith(('L_','target_bin')):
   pairs.append([int(a),int(b)])
   for z,u in ((g,y),(h,x)):
    if z.startswith('L_finger_'):
     if u in cookie:finger[int('outer' in z),cookie[u]]=True
     if u==e._target_bin_body:gripbox=True
    if z.startswith('target_bin') and u in cookie:box[cookie[u]]=True
 inside=tuple(e.privileged_cookie_in_target(i) for i in range(n))
 return dict(qpos=d.qpos.copy(),qvel=d.qvel.copy(),ctrl=d.ctrl.copy(),act=d.act.copy(),warmstart=d.qacc_warmstart.copy(),time=d.time,last_action=e.last_applied_action,state=obs['observation.state'].copy(),eef=obs['observation.eef_pose'].copy(),cookie_pos=d.xpos[ids],cookie_quat=d.xquat[ids],box_pos=d.body('target_bin').xpos.copy(),box_quat=d.body('target_bin').xquat.copy(),source_pos=d.body('source_bin').xpos.copy(),source_quat=d.body('source_bin').xquat.copy(),in_box=np.asarray(inside,bool),columns=e.target_column_counts(inside),finger=finger,contact=finger.any(0),box_contact=box,grip_box=gripbox,safety=bool(obs['safety_stop']),hold=e._success_hold_count),pairs

def run(i,student,plan):
 task,seed=PLAN[i];folder=O/f'{task}_{seed}';folder.mkdir();b=bench(task);e=b.create_env(render_cameras=True);student.inference_seed=seed
 rows=[];closed=False;release=None;base=set();history=[];reason=None;last={};start=now();images={};current={};chunks=[]
 original=e.step;act=student.act
 def choose(obs,prompt):
  assert prompt=='Fill the target box.' and not torch.is_autocast_enabled('cuda')
  t=len(rows);current['obs']=obs
  if not t:
   assert ident(e.randomization_metadata)==ident(plan['resets'][str(seed)])
   write(folder/'reset.json',dict(metadata=b.last_attempt_metadata,geoms=[e.model.geom(j).name for j in range(e.model.ngeom)]))
   for k in CAMS:
    im=obs['observation.images.'+k];assert im.shape==(256,256,3) and im.dtype==np.uint8,(k,im.shape,im.dtype)
    images[k]=np.lib.format.open_memmap(folder/(k+'.npy'),mode='w+',dtype='uint8',shape=(b.max_steps,256,256,3))
  for k in CAMS:images[k][t]=obs['observation.images.'+k]
  return act(obs,prompt)
 def step(cmd):
  nonlocal closed,release,base,reason,last
  t=len(rows);r,pairs=probe(e,current['obs']);obs,reward,term,trunc,info=original(cmd);last=obs
  r.update(action=np.array(info['applied_action']),raw=student.last_raw_action[:8].copy(),requested=cmd.copy(),chunk=t//50,chunk_start=t//50*50,success_after=bool(info['success']),safety_after=bool(obs['safety_stop']),term=bool(term),trunc=bool(trunc),in_box_after=np.array(info['cookies_in_target_mask'],bool));rows.append(r)
  ids=set(np.flatnonzero(r['in_box_after']).tolist());grip=r['action'][7];history.append(ids);event=''
  if grip<=.36 and not closed:
   closed=True;event='close';base=set(np.flatnonzero(r['in_box']).tolist());release=None
  elif grip>=.37 and closed:closed=False;release=t;event='release'
  if release is not None and t>=release+20 and all(x==ids for x in history[-5:]):
   event='stable';release=None
   if not base<=ids or len(ids)-len(base)!=5:reason='stable_nonfive_or_loss'
  if not term and not trunc and (reason or (t>=599 and not any(x['action'][7]<=.36 for x in rows)) or (closed and t>=499 and all(x['action'][7]<.37 for x in rows[-500:]))):
   reason=reason or 'no_close_600_or_no_release_500';student.finished=True
  if event or t%100==0:log((task,seed,t,event,sorted(ids),reason))
  print(json.dumps(dict(t=t,pre_geom_pairs=pairs,transition=event,after_ids=sorted(ids),success=bool(info['success']),safety=bool(obs['safety_stop']))),file=events)
  return obs,reward,term,trunc,info
 student.act=choose;student.finished=False;e.step=step
 try:
  with (folder/'events.jsonl').open('x') as events:score=b.run_episode(student,seed,env=e).to_dict()
  after,pairs=probe(e,last);np.savez(folder/'after.npz',**after)
  data={k:np.asarray([r[k] for r in rows]) for k in rows[0]};np.savez(folder/'steps.npz',**data);n=len(rows)
  assert np.array_equal(data['in_box_after'][-1],after['in_box']) and np.array_equal(data['in_box_after'][:-1],data['in_box'][1:]);assert np.array_equal(data['action'][:-1],data['last_action'][1:]);assert np.array_equal(data['action'][-1],after['last_action'])
  for k,a in images.items():
   a.flush();p=folder/(k+'.npy');offset=a.offset;a._mmap.close()
   # 最后只保留实际动作前帧，文件头长度不变。
   with p.open('r+b') as f:
    np.lib.format.write_array_header_1_0(f,dict(descr='|u1',fortran_order=False,shape=(n,256,256,3)));assert f.tell()==offset;f.truncate(offset+n*256*256*3)
   z=np.load(p,mmap_mode='r');assert z.shape==(n,256,256,3) and z[0].std()>1 and z[-1].std()>1
  assert all(np.isfinite(x).all() for x in data.values());assert score['steps']==n and n<=b.max_steps
  result=dict(start=start,end=now(),task=task,seed=seed,inference_seed=seed,model=str(MODEL),steps=n,profile='basic',protocol='course-v1',max_steps=b.max_steps,diagnostic_cut=reason if not (data['term'][-1] or data['trunc'][-1]) else None,after_geom_pairs=pairs,score=score,verification='passed')
  write(folder/'meta.json',result);log((folder,n,score['success'],score['cookies_in_target'],reason))
 finally:student.act=act;e.close()

def launch():
 global np,torch
 plan=read(O/'plan.json');assert __debug__ and plan['plan']==list(map(list,PLAN))
 first,end=map(int,sys.argv[1:]);assert 0<=first<end<=6
 for t,s in PLAN[:first]:assert (O/f'{t}_{s}/meta.json').exists()
 for t,s in PLAN[first:end]:assert not (O/f'{t}_{s}').exists()
 assert shutil.disk_usage(O).free>30*1024**3
 table=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
 gpu=min((tuple(map(int,x.split(','))) for x in table.splitlines() if int(x.split(',')[2])>=20480),key=lambda x:(x[1],x[3],x[0]));g=str(gpu[0]);os.environ.update(CUDA_VISIBLE_DEVICES=g,MUJOCO_GL='egl',MUJOCO_EGL_DEVICE_ID=g,PYOPENGL_PLATFORM='egl',HF_HUB_OFFLINE='1',A3_SMOLVLA_SDPA='1',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',OMP_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1')
 receipt=dict(start=now(),pid=os.getpid(),host=socket.gethostname(),ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19],boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),argv=sys.argv,python=sys.executable,gpus=table,selected=g,cuda_visible_devices=g,mujoco_egl_device_id=g,program_device='cuda:0');write(O/(tag+'.launch.json'),receipt);log(receipt)
 import numpy as np,torch
 from a3_dual_arm_sim.policies.smolvla import SmolVLAPolicyPlugin
 from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
 # 只加载独立005006的精度函数，不调用评测或教师入口。
 spec=importlib.util.spec_from_file_location('precision005006',C.parent/'20261218_005006/a3_teacher/training_precision.py');p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p);evidence=[]
 assert torch.cuda.current_device()==0 and torch.cuda.device_count()==1 and p.precision_marker(MODEL)
 with p.install_requested_sdpa(),torch.autocast('cuda',enabled=False):
  with p.scoped_fp32_loader(SmolVLAPolicy,MODEL,mode='eval',on_load=evidence.append,require_fp32=True):student=SmolVLAPolicyPlugin(MODEL,n_action_steps=50,num_steps=25,device='cuda')
  cfg=student._policy.config;assert (cfg.chunk_size,cfg.n_action_steps,cfg.num_steps,cfg.use_amp,student._state_dim,student._action_dim)==(50,50,25,False,8,8);assert evidence[0]['expert_projection_dtypes']=={'torch.float32':155}
  write(O/(tag+'.precision.json'),dict(evidence=evidence,autocast=torch.is_autocast_enabled('cuda'),device=str(next(student._policy.parameters()).device),sdpa=True,chunk=50,execute=50,flow=25,workers=1,precision_module=p.__file__))
  for i in range(first,end):run(i,student,plan)
if __name__=='__main__':
 tag='capture_'+now().replace(':','_');code=1
 try:launch();code=0
 finally:write(O/(tag+'.exit.json'),dict(pid=os.getpid(),end=now(),code=code))
