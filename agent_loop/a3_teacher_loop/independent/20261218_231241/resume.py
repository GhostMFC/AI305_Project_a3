import numpy as np
from a3_dual_arm_sim.controllers.course_expert import A3Course2x10Expert,A3Course2x5Expert,CookiePhase
from a3_dual_arm_sim.controllers.placement_order import ordered_column
from a3_dual_arm_sim.data.collect_smolvla_dagger_cli import GateState,TakeoverPolicy,STALL_DEFAULTS
from rounds import ids

def physical(e):
 d=e.data
 return np.concatenate([a.ravel() for a in (d.qpos,d.qvel,d.ctrl,d.act,d.mocap_pos,d.mocap_quat,e.last_applied_action,d.qacc_warmstart)])

def resume(e,task,seed,done,held,rec):
 # 只接收规范列顺序。半列要求对象中心位于已填一端，拒接占用下一组空间的状态。
 before=physical(e);big=task=='2x10'; k=len(done)//5
 assert len(done)==5*k and len(set(done))==len(done) and k<(4 if big else 2)
 mask=[e.privileged_cookie_in_target(i) for i in range(len(e._cookie_bodies))]
 assert sorted(done)==ids(mask) and not set(done)&set(held)
 cols=e.target_column_counts(mask);limit=10 if big else 5
 expect=[min(len(done),limit),max(len(done)-limit,0)]
 assert [cols[ordered_column(e,i)] for i in range(2)]==expect,(cols,expect)
 slots=np.array(e.TARGET_SLOTS_LOCAL); centers=np.unique(slots[:,0]);rec['columns']=cols
 for j in range(k):
  pts=np.array([e.privileged_cookie_target_position(i) for i in done[5*j:5*j+5]])
  col=ordered_column(e,j//2 if big else j);assert np.all(np.argmin(abs(pts[:,0,None]-centers),1)==col)
  if big and k%2 and j==k-1: assert np.max(pts[:,1])<0,pts
 x=A3Course2x10Expert(e,first_grasp=5,sampling_seed=seed) if big else A3Course2x5Expert(e)
 x.completed_cookie_indices=list(done);x.batch_index=k
 if held:
  assert len(held)==len(set(held))==5
  src=np.array(e.SOURCE_POSITIONS);assert np.ptp(src[held,0])<1e-6
  x.batch_indices=sorted(held,key=lambda i:src[i,1]);x.current_cookie_index=x.batch_indices[0];x.target_slot_index=k
  x.selected_source_column_index=int(np.argmin(abs(np.unique(src[:,0])-src[held[0],0])))
  chain,forces=x._contact_chain();rec['forces']=forces.tolist();assert chain,'悬空对象未形成双指受力链'
  x._opening=float(e.last_applied_action[7]);assert 0<=x._opening<=.36
  r=e.data.site_xmat[x._l_site].reshape(3,3);x._held_offsets=(x._positions()-e.data.site_xpos[x._l_site])@r
  x._group_offset=x._held_offsets.mean(0);x.release_opening=.49
  if big:x._set_release_opening()
  x.batch_reports.append(dict(cookies=x.batch_indices,released=False,origin='student_lift'))
  x._advance(CookiePhase.MOVE_TO_SLOT);x._place_pose(.06);rec.update(offset=x._group_offset.tolist(),opening=x._opening,release=x.release_opening)
 else:
  assert not any(any(e.privileged_left_finger_contacts(i)) for i in range(len(mask))),'空手分支仍有接触'
 rec['init_error']=float(abs(physical(e)-before).max());assert rec['init_error']==0
 return x
