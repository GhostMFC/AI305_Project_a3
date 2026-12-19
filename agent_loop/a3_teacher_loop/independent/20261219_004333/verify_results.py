"""只核验已有三模型原始报告；不启动模型、仿真或训练。"""
import argparse, json
from pathlib import Path
from eval_common import *

def verify(root):
 root=Path(root); models,expected,plan=context(root)
 from a3_teacher.training_view import checkpoint_stats
 stats={r:checkpoint_stats(Path(m)) for r,m in models.items()}
 if any(v!=stats['parent'] for v in stats.values()): raise ValueError('三模型processor统计不一致')
 configs={r:{n:read(Path(m)/n) for n in ('policy_preprocessor.json','policy_postprocessor.json')} for r,m in models.items()}
 if any(v!=configs['parent'] for v in configs.values()): raise ValueError('三模型processor配置不一致')
 complete=read(root/'evaluation_complete.json'); identity=read(root/'evaluation_identity.json')
 if complete.get('status')!='complete' or complete.get('models')!=models or identity.get('models')!=models or identity.get('panel')!=PANEL or identity.get('plan')!=plan or identity.get('parent_reused') is not False: raise ValueError('冻结评测身份不一致')
 if unfinished(root,expected) or read(root/'unfinished.json')['episodes'] or any(identity.get(k)!=v for k,v in dict(panel_mtime_ns=PANEL_MTIME_NS,workers=WORKERS,n_action_steps=N_ACTION_STEPS,num_steps=NUM_STEPS,timeout_seconds=EPISODE_TIMEOUT,autocast="no",strict_fp32_expert=True,diagnostic_mode="off",repeats=1,retries=1,inference_seed='episode_seed',steps=MAX_STEPS,max_concurrent=3).items()): raise ValueError('panel identity or unfinished')
 counts=dict(screen_per_model=len(expected),screen_total=len(expected)*len(models),offline_per_model=80,offline_total=240)
 if any(complete.get(k)!=v for k,v in counts.items()) or identity.get('heldout_plan')!=str(HELDOUT): raise ValueError('闭环/离线数量或计划不符')
 from evaluate import classify
 seen=set(); profiles={}
 events=lines(root/'evaluation_resources.jsonl'); starts={e['token']:e for e in events if e.get('event')=='start'}; finishes={e['token']:e for e in events if e.get('event')=='finish'}
 if len(starts)!=sum(e.get('event')=='start' for e in events) or len(finishes)!=sum(e.get('event')=='finish' for e in events) or set(starts)!=set(finishes): raise ValueError('进程账本未对账')
 for ev in lines(root/'evaluation_gpu.jsonl'):
  eligible=[g for g in ev['inventory'] if g['memory_total']-g['memory_used']>=GPU_FREE_MIB]
  chosen=min(eligible,key=lambda g:(g['memory_used'],g['utilization'],g['index']))
  if ev['gpu']!=chosen or ev['cuda_visible_devices']!=str(chosen['index']) or ev['mujoco_egl_device_id']!=str(chosen['index']) or ev['program_device']!='cuda:0': raise ValueError('GPU选择/映射不符合实时最低占用策略')
 points=[]
 for rec in finishes.values():
  if rec['timeout_seconds']>EPISODE_TIMEOUT: raise ValueError('单任务timeout超额')
  if rec.get('kind')=='screen': points += [(rec['start'],1),(rec['end'],-1)]
 c=0
 for _,d in sorted(points,key=lambda x:(x[0],x[1])):
  c+=d
  if c>MAX_CONCURRENT: raise ValueError('超过3路闭环并发')
 summaries={}; idx={}; offline={}; invalid={}; above={}
 for role,model in models.items():
  rows=lines(root/f'screen_{role}.jsonl'); valid={}; attempts={}
  for row in rows:
   key=(row['task'],row['profile'],row['seed'],row['repeat']); full=(*key,row['attempt'])
   if key not in expected or full in attempts or row['attempt'] not in (1,2): raise ValueError('闭环面板/尝试异常')
   attempts[full]=row; rec=finishes[row['token']]
   if row['role']!=role or row['token'] in seen or rec['kind']!='screen' or row!=classify(rec): raise ValueError('screen evidence mismatch')
   seen.add(row['token'])
   for f in ('command','returncode','report','log','start','end','role','task','profile','seed','repeat','attempt'):
    if row[f]!=rec[f]: raise ValueError('退出账本与成绩不一致: '+f)
   if row['valid']:
    verify_row(row,model)
    if key in valid: raise ValueError('重复有效回合')
    valid[key]=row
  if set(valid)!=expected or len(valid)!=60: raise ValueError('必须每模型60个唯一有效闭环回合')
  for full,row in attempts.items():
   if full[-1]==2:
    prev=attempts.get((*full[:-1],1))
    if prev is None or prev['valid']: raise ValueError('仅首次无效允许一次补跑')
  saved=read(root/f'screen_{role}_complete.json')
  if saved['rows']!=[valid[k] for k in sorted(valid)] or saved['invalid_attempts']!=[r for r in rows if not r['valid']]: raise ValueError('闭环完成汇总与原始账本不一致')
  idx[role]=valid; summaries[role]={task:metrics(list(valid.values()),task) for task in ('2x5','2x10')}
  invalid[role]=[{'token':r['token'],'reason':r['validity_reason'],'report':r['report'],'log':r['log']} for r in rows if not r['valid']]
  profiles[role]={t:{p:metrics([r for r in valid.values() if r['profile']==p],t) for p in COUNTS} for t in PANEL}
  above[role]=[{'task':r['task'],'profile':r['profile'],'seed':r['seed'],'repeat':r['repeat'],'cookies_in_target':r['cookies_in_target']} for r in valid.values() if r['cookies_in_target']>(10 if r['task']=='2x5' else 20)]
  off=read(root/f'offline_{role}_complete.json'); summary,by_task=offline_summary(model,Path(off['output']),plan)
  if off['summary']!=summary or off['by_task']!=by_task: raise ValueError('离线汇总不一致')
  matches=[e for e in finishes.values() if e.get('kind')=='offline' and e.get('role')==role and e.get('output')==off['output'] and e.get('returncode')==0 and not e.get('reason')]
  if len(matches)!=1 or sum(e['kind']=='offline' and e['role']==role and e.get('returncode')==0 and not e.get('reason') for e in finishes.values())!=1: raise ValueError('离线缺少唯一成功进程证据')
  targets={r['sample_id']:r['target'] for r in lines(off['output'])}
  if role=='parent': parent_targets=targets
  elif targets!=parent_targets: raise ValueError('离线三模型目标动作不一致')
  offline[role]={'output':off['output'],'summary':summary,'by_task':by_task}
 if seen!={k for k,v in finishes.items() if v['kind']=='screen'}: raise ValueError('unaccounted screen runs')
 paired={}
 for a,b in (('parent','midpoint'),('parent','final'),('midpoint','final')):
  pair={}
  for task in ('2x5','2x10'):
   keys=sorted(k for k in expected if k[0]==task); target=10 if task=='2x5' else 20
   d=[idx[b][k]['cookies_in_target']-idx[a][k]['cookies_in_target'] for k in keys]
   sa=[bool(idx[a][k]['success']) and not idx[a][k]['safety_termination'] for k in keys]; sb=[bool(idx[b][k]['success']) and not idx[b][k]['safety_termination'] for k in keys]
   pair[task]={'pairs':len(keys),'improved':sum(x>0 for x in d),'regressed':sum(x<0 for x in d),'tied':sum(x==0 for x in d),'mean_cookie_change':sum(d)/len(d),'mean_fraction_change':sum(d)/len(d)/target,'success_gained':sum(not x and y for x,y in zip(sa,sb)),'success_lost':sum(x and not y for x,y in zip(sa,sb)),'success_rate_change':(sum(sb)-sum(sa))/len(keys)}
   pair[task]['safety_change']=summaries[b][task]['safety_terminations']-summaries[a][task]['safety_terminations']
   group=pair[task]['by_profile']={}
   for profile in COUNTS:
    ii=[i for i,k in enumerate(keys) if k[1]==profile]
    changes=[d[i] for i in ii]; n=len(ii)
    group[profile]=dict(pairs=n,improved=sum(x>0 for x in changes),regressed=sum(x<0 for x in changes),tied=changes.count(0),
     mean_cookie_change=sum(changes)/n,mean_fraction_change=sum(changes)/n/target,
     success_gained=sum(sb[i] and not sa[i] for i in ii),success_lost=sum(sa[i] and not sb[i] for i in ii),
     success_rate_change=sum(sb[i]-sa[i] for i in ii)/n,
     safety_change=profiles[b][task][profile]['safety_terminations']-profiles[a][task][profile]['safety_terminations'])
  paired[a+'_to_'+b]=pair
 total=eval_seconds(root); offline_s=stage_seconds(root,'offline'); screen_s=stage_seconds(root,'screen'); budget=float(identity['budget_seconds'])
 training=check_budget(root,budget)
 if total>budget or training+total>TOTAL_SECONDS: raise ValueError('累计墙钟超过预算')
 if any(complete[k]!=v for k,v in dict(evaluation_seconds=total,screen_seconds=screen_s,offline_seconds=offline_s,budget_seconds=budget).items()): raise ValueError('完成回执与实际用时不符')
 value={'status':'verified','checked_at':now(),'models':models,'processor_evidence':{'statistics':stats,'statistics_equal':True,'configs':configs,'configs_equal':True},'by_profile':profiles,'summary':summaries,'paired':paired,'offline':offline,'above_target_raw_counts':above,'invalid_attempts':invalid,'screen_reports':len(seen)-sum(map(len,invalid.values())),'screen_attempts':len(seen),'retries':{role:[r for r in valid.values() if r['attempt']==2] for role,valid in idx.items()},'missing':unfinished(root,expected),'max_steps':MAX_STEPS,'panel':PANEL,'offline_starts':240,'offline_seconds':offline_s,'screen_seconds':screen_s,'evaluation_seconds':total,'budget_seconds':budget,'queue_wait_counted':False,'training_seconds':training,'remaining_seconds':TOTAL_SECONDS-training-total}
 write(root/('verification_'+stamp()+'.json'),value); write(root/'verification.json',value)
 text='# 三模型限定独立评测核验\n\n闭环：course-v1；两任务均最多1700步；每模型2x5与2x10各basic、medium、advanced各10回合，每组均用环境seed 0–9，共60个联合身份，推理seed与环境seed相同。官方success仅在无安全终止时计入；入盒原计数不封顶。\n\n|模型|任务|回合|成功|平均入盒|平均目标比例|安全终止|\n|---|---|---:|---:|---:|---:|---:|\n'
 for role,ss in summaries.items():
  for task,v in ss.items(): text+=f"|{role}|{task}|{v['episodes']}|{v['successes']}/{v['episodes']}|{v['mean_cookies']:.4f}|{v['mean_fraction']:.4%}|{v['safety_terminations']}|\n"
 text+='\n配对严格按(task, profile, 环境seed)，每任务30对。离线三模型均使用同一冻结80起点，episode-macro关节/夹爪MAE、RMSE详见 verification.json。\n\n|配对|任务|改善/下降/持平|平均入盒变化|成功率变化|\n|---|---|---|---:|---:|\n'
 for name,pair in paired.items():
  for task,v in pair.items(): text+=f"|{name}|{task}|{v['improved']}/{v['regressed']}/{v['tied']}|{v['mean_cookie_change']:+.4f}|{v['success_rate_change']:+.2%}|\n"
 text+='\n|任务|难度|模型|完整成功率|平均入盒|平均比例|安全终止|\n|---|---|---|---:|---:|---:|---:|\n'
 for task in PANEL:
  for profile in COUNTS:
   for role in ROLES:
    v=profiles[role][task][profile]
    text+=f"|{task}|{profile}|{role}|{v['success_rate']:.2%}|{v['mean_cookies']:.4f}|{v['mean_fraction']:.4%}|{v['safety_terminations']}|\n"
 text+='\n|任务|难度|配对|完整成功率变化|平均入盒变化|比例变化|安全终止变化|\n|---|---|---|---:|---:|---:|---:|\n'
 for task in PANEL:
  for profile in ('全部',*COUNTS):
   for name,pair in paired.items():
    v=pair[task] if profile=='全部' else pair[task]['by_profile'][profile]
    text+=f"|{task}|{profile}|{name}|{v['success_rate_change']:+.2%}|{v['mean_cookie_change']:+.4f}|{v['mean_fraction_change']:+.4%}|{v['safety_change']:+d}|\n"
 text+='\n|任务|模型|50步逐集宏平均|MAE|RMSE|\n|---|---|---|---:|---:|\n'
 for task in PANEL:
  for role in ROLES:
   for group in ('arm_all','gripper'):
    v=offline[role]['by_task'][task]['metrics']['all'][group]
    text+=f"|{task}|{role}|{group}|{v['mae']:.6f}|{v['rmse']:.6f}|\n"
 text+=f"\n有效闭环 {value['screen_reports']}，无效 {sum(map(len,invalid.values()))}，补跑 {sum(map(len,value['retries'].values()))}，缺失 {len(value['missing'])}。\n"
 text+=f"\n预算口径：GPU排队等待不计；离线运行 {offline_s:.1f}s、闭环运行 {screen_s:.1f}s，二者均进入总评测预算；运行区间并集 {total:.1f}s / 传入 {budget:.1f}s。\n\n超过10/20目标的原始入盒计数共 {sum(map(len,above.values()))} 条，单列于 verification.json，未裁剪。无效尝试保留，最多一次补跑且不作为模型失败计分。\n"
 for role,p in models.items(): text+=f'\n{role}: `{p}`\n'
 (root/('RESULT_'+stamp()+'.md')).write_text(text,encoding='utf-8')
 return value

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--run-root',type=Path,default=R); a=ap.parse_args()
 try: print(json.dumps(verify(a.run_root),ensure_ascii=False))
 except BaseException as e: append(a.run_root/'verification_failures.jsonl',{'at':now(),'error':f'{type(e).__name__}: {e}'}); raise
if __name__=='__main__': main()
