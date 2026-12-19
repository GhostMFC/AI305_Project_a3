from resume import *
from capture_plan import bench,O,MODEL,read,write,now,PLAN
import capture,sys,os,traceback
from rounds import rounds
capture.np=np
R=O.parent; cams=capture.CAMS
class Prefix:
 def bind_env(self,e):pass
 def reset(self,ctx):self.t=0
 def act(self,obs,task):
  u=data['action'][self.t];self.t+=1;return u.copy()
class Policy(TakeoverPolicy):
 def act(self,obs,task):
  t=self.step;row,_=capture.probe(self.env,obs);rows.append(row)
  if t<=cut:
   if old:
    pairs={'state':(row['state'],raw[t]['observation_before']['observation.state'])}
    if t:
     a=raw[t-1]['after'];pairs.update({k:(row[k],a[v]) for k,v in zip(['cookie_pos','cookie_quat','box_pos','box_quat','in_box'],['cookie_positions','cookie_quaternions','target_position','target_quaternion','cookies_in_target_mask'])})
   else:pairs={k:(v,data[k][t]) for k,v in row.items()}
   if t:pairs['applied']=(row['last_action'],data['action'][t-1])
   for k,(v,w) in pairs.items():
    err=float(np.max(abs(np.asarray(v,float)-w),initial=0));errors[k]=max(err,errors.get(k,0));assert err<=1e-7,(t,k,err)
   if t<cut:return super().act(obs,task)
   assert t+1==self.cfg['force_at'];rec['replay']=True
   self.expert=resume(self.env,kind,seed,done,held,rec);self.gate.taken=True;self.gate.takeover_step=t+1
   rec['takeover']=True;print('gate',t,rec)
   if render and not old:
    rec['frame_mae']={k:float(abs(obs['observation.images.'+k].astype(float)-np.load(parent/(k+'.npy'),mmap_mode='r')[t]).mean()) for k in cams}
  if render:
   for k in cams:frames[k].append(obs['observation.images.'+k].copy())
  x=self.expert;phases.append(x.phase.name);self.step+=1
  if self.step>cut+1500:raise RuntimeError('suffix limit')
  u=x.act(obs,task);assert len(u)==14;u[13]=2*row['last_action'][15]-1
  return u

def execute():
 b=bench(kind);e=b.create_env(render_cameras=render);pol=Policy(Prefix(),GateState(),dict(STALL_DEFAULTS,force_at=cut+1),20)
 try:
  score=b.run_episode(pol,seed,env=e).to_dict();x=pol.expert
  rec.update({k:score.get(k) for k in ['steps','success','cookies_in_target','failure_reason','safety_reason']});rec.update(phase=x.phase.name,reason=x.failure_reason,reports=x.batch_reports,safety=e._safety_stop)
  assert not e._safety_stop or not score['success'];assert len(rows)==score['steps']
  # 末状态绕开图像重绘，只取物理量。
  final,_=capture.probe(e,{'observation.state':e.current_joint_action,'observation.eef_pose':np.zeros_like(rows[-1]['eef']),'safety_stop':e._safety_stop});rows.append(final)
  vals={k:np.array([r[k] for r in rows]) for k in rows[0]};act=vals['last_action'][1:];L=len(act)-cut
  rr=rounds(act,*[vals[k] for k in ['cookie_pos','contact','in_box','columns','box_contact']],score['success']);rec.update(rounds=rr,L=L,starts=max(L-49,0),phases=[[cut+i,s] for i,s in enumerate(phases) if not i or phases[i-1]!=s])
  delta=abs(np.diff(act[cut-1:],axis=0));rec.update(first_delta=delta[0].tolist(),max_delta=delta.max(0).tolist(),right_drift=float(abs(act[cut:,8:]-act[cut-1,8:]).max()))
  np.savez(out/'physics.npz',**vals)
  rec['chain_ok']=len(rr)==(4 if kind=='2x10' else 2) and all(r['ok'] and r['before_ok'] and len(r['base'])==5*i for i,r in enumerate(rr))
  rec['export']=bool(render and score['success'] and L>=50 and rec['chain_ok'] and not rec['safety'] and rec['right_drift']<1e-6)
  if rec['export']:
   assert len(frames[cams[0]])==L and np.array_equal(act[:cut],data['action'][:cut]);np.save(out/'state.npy',vals['state'][cut:-1]);np.save(out/'action.npy',act[cut:])
   for k in cams:np.save(out/(k+'.npy'),np.stack(frames[k]))
 finally:e.close()
if __name__=='__main__':
 idx=int(sys.argv[1]);old=idx==-1;render=sys.argv[2]=='rgb';tag=sys.argv[3];print(os.getpid(),now(),sys.argv)
 if old:
  kind,seed='2x5',24000;parent=R.parent/'20261218_223216';f=next(a['path'] for a in read(parent/'events.json') if 'pool_parent_2x5_basic_seed24000_' in a['path']);raw=[__import__('json').loads(l) for _,l in zip(range(44),open(f))];data=dict(action=np.array([r['applied_action'] for r in raw]));plan=dict(far=[24,[],[]],near=[43,[],[]])
 else:
  kind,seed=PLAN[idx];parent=O/f'{kind}_{seed}';data=dict(np.load(parent/'steps.npz'));plan=read(R/f'points{idx}.json');control=bool(read(parent/'meta.json')['score']['success']);assert not control or (tag=='control' and not render)
 assert 0<=plan['far'][0]<plan['near'][0];failed=False
 for side in ['near','far']:
  cut,done,held=plan[side];out=R/f'{tag}_{kind}_{seed}_{side}';out.mkdir();rows=[];errors={};phases=[];frames={k:[] for k in cams}
  rec=dict(start=now(),parent=f if old else str(parent),branch=out.name,task=kind,seed=seed,model='legacy' if old else str(MODEL),instruction='Fill the target box.',cut=cut,chunk_start=None if old else int(data['chunk_start'][cut]),done=done,held=held,protected=old,replay=False,takeover=False,errors=errors)
  try:execute()
  except Exception:rec['error']=traceback.format_exc();failed=True;print(rec['error'])
  rec['end']=now();write(out/'receipt.json',rec);print(rec)
 sys.exit(int(failed))
