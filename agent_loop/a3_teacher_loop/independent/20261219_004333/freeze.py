"""只核对原始数据、无渲染重置并冻结两份清单。"""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
from raw_inventory import HOME, IMPROVED, Path
from a3_teacher.course_manifest import build_manifest
from datetime import datetime
from zoneinfo import ZoneInfo
from raw_inventory import DATA,TASKS,LEVELS,inventory,buckets,Counter,np,json,random
from a3_dual_arm_sim.workflows.benchmark_cookie_batch_cli import make_cookie_benchmark,load_randomization_config,load_cookie_2x10_settings
if not __debug__: raise RuntimeError('禁止 -O')
R=DATA/'runs/independent/20261219_004333'
OLD=R.parent/'20261218_005006'
SEED=1141919
SELECTION_SEED=123
HISTORY=set(range(22000,22030))|set(range(22050,22060))|set(range(210000,210005))|set(range(210100,210105))
def read(p): return json.loads(p.read_text())
def save(name,obj):
    p=R/name
    if p.exists():
        assert read(p)==obj,name
        return
    with p.open('x') as f: json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
def seeds(panel): return {s for d in panel.values() for a in d.values() for s in a}

def panel(old,blocked):
    chosen={t:{} for t in TASKS}; seen=set(); groups=[]
    assert old['protocol']=='course-v1' and len(old['groups'])==6
    for j,g in enumerate(old['groups']):
        t,d=TASKS[j//3],LEVELS[j%3]
        assert (g['task'],g['profile'])==(t,d)
        assert set(range(10)).isdisjoint(blocked),(t,d,set(range(10))&blocked)
        cfg,first=load_cookie_2x10_settings(None) if t=='2x10' else (load_randomization_config(None),None)
        cfg['profile']=d
        b=make_cookie_benchmark(task=t,protocol='course-v1',profile=d,first_grasp=first,source_column=cfg['source_column'],randomization_settings=cfg,max_steps=1700,render=False)
        opts=dict(randomize_cookies=b.randomize_cookies,randomize_boxes=b.randomize_boxes,randomize_source_bin=b.randomize_boxes,randomize_target_bin=b.randomize_boxes,source_bin_noise_m=b.source_bin_noise_m,target_bin_noise_m=b.target_bin_noise_m,target_bin_yaw_noise_rad=b.target_bin_yaw_noise_rad,randomization_profile=b.profile,randomization_settings=b.randomization_settings)
        assert opts==g['options'],(t,d,opts)
        candidates={}
        env=b.create_env(render_cameras=False); valid=[]; excluded={}
        try:
            for seed in range(10):
                obs,info=env.reset(seed=seed,options=dict(opts,appearance_seed=seed))
                meta=json.loads(json.dumps(env.randomization_metadata,allow_nan=False))
                candidates[str(seed)]=meta
                assert info['seed']==seed and not info['policy_camera_rendering'] and not info['success'] and not info['cookies_in_target'] and not obs['safety_stop'],info
                assert all(np.isfinite(x).all() for x in (env.data.qpos,env.data.qvel,obs['observation.state']))
                identity=json.dumps([meta[k] for k in ('source_bin_position','target_bin_position','target_bin_quaternion','cookie_positions','cookie_quaternions')])
                assert (t,d,identity) not in seen,(t,d,seed)
                seen.add((t,d,identity)); valid.append(seed)
        finally: env.close()
        chosen[t][d]=valid
        groups.append(dict(task=t,profile=d,range_inclusive=[0,9],required=10,first_grasp=first,
                           options=opts,candidates=candidates,excluded=excluded,valid_order=valid,draw_order=valid))
        print(t,d,len(valid),valid,flush=True)
    keys=[(t,d,s) for t in TASKS for d in LEVELS for s in chosen[t][d]]
    assert len(set(keys))==len(seen)==60 and seeds(chosen)==set(range(10))
    save('panel_manifest.json',dict(protocol='course-v1',max_steps=1700,panel=chosen,groups=groups,
         scenario_keys=[list(k) for k in keys],appearance_seed='environment seed',unique_finite_resets=len(seen)))
    return chosen

def main():
    R.mkdir(parents=True,exist_ok=True)
    hist=read(DATA/'runs/phase_cpu/20261215_233046/index_20261215_233046.json')
    old=read(OLD/'panel_manifest.json'); base=read(OLD/'manifest.json')
    protected=HISTORY.copy(); training=set()
    for path in [Path(r['path']) for r in base['episodes']]:
        with (path/'a3_episode_metadata.jsonl').open() as f:
            training.update(json.loads(line)['seed'] for line in f)
        if (path/'collection_manifest.json').exists():
            protected.update(read(path/'collection_manifest.json').get('holdout_seeds',[]))
    chosen=panel(old,protected|training)
    blocked=protected|seeds(chosen)
    for p in sorted(R.parent.glob('*/panel_manifest.json')):
        if p.parent.name<R.name: blocked.update(seeds(read(p)['panel']))
    sources,raw=inventory(); buckets(raw)
    assert sources==base['source_offsets'] and len(hist)==1553
    for x,y in zip(raw[:len(hist)],hist,strict=True):
        assert {k:x[k] for k in y}==y,(x['global_episode'],[k for k in y if x[k]!=y[k]])
        if x['source_index']==0 and x['task']=='2x10': assert x['dataset_episode_id']==749+x['source_local_episode_id']<845
    rows=[r for r in raw if r['candidate']]
    excluded=[r for r in raw if r['in_catalog'] and not r['candidate']]
    assert len(excluded)==4 and all(r['task']=='2x10' and r['evidence']=='seed_and_command' for r in excluded)
    assert {x['seed'] for x in raw}==training and len({x['seed'] for x in rows})==len(rows)==2103
    assert all(r['actual_grasps'] for r in rows if r['task']=='2x10')
    assert {r['seed'] for r in rows}.isdisjoint(blocked)
    base=build_manifest(R.name,[dict(source=Path(s['path']).name,path=s['path']) for s in sources],stage='S1-A')
    rng=random.Random(SELECTION_SEED); selected=[]; counts={}; split={}
    for j in range(6):
        target=128
        t,d=TASKS[j//3],LEVELS[j%3]
        pool=sorted((r for r in rows if r['selected'] and r['task']==t and r['level']==d),key=lambda r:(r['source_path'],r['dataset_episode_id']))
        counts[t+'|'+d]=len(pool); group=[]
        n=min(target,sum(r['source_path']==str(IMPROVED) for r in pool))
        for priority,k in [(True,n),(False,target-n)]:
            sub=[r for r in pool if (r['source_path']==str(IMPROVED))==priority]
            assert len(sub)>=k,(t,d,priority,len(sub),k)
            split[f'{t}|{d}|{priority}']={'available':len(sub),'drawn':k}
            if k: group.extend(rng.sample(sub,k))
        for r in group:
            length=r['source_end']-r['source_start']; assert length>=50
            selected.append(dict(r,profile=d,length=length,concatenated_frame_start=r['global_start'],concatenated_frame_end=r['global_start']+length,legal_starts=length-49))
    assert len({r['seed'] for r in selected})==len(selected)==768
    assert sum(r['source_path']==str(IMPROVED) for r in selected)==528
    tasks={t:[r['global_episode'] for r in selected if r['task']==t] for t in TASKS}
    passes={'2x5':1,'2x10':1}
    N={t:sum(r['legal_starts'] for r in selected if r['task']==t) for t in TASKS}
    B={t:(N[t]+15)//16*passes[t] for t in TASKS}; T=sum(B.values()); M=(T+1)//2; W=(T+39)//40
    cfg=dict(seed=SEED,tasks=tasks,passes=passes,total_steps=T,save_steps=[M,T],warmup_steps=W,batch_size=16,shuffle='partition_frame',stage_weights=[1]*6)
    m=dict(base,manifest_id=R.name,created_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'),independent_selection='mixed768_'+R.name,selection_seed=SELECTION_SEED,source_offsets=sources,selected_episodes=selected,selected_episode_indices=[r['global_episode'] for r in selected],task_interleaving=cfg)
    stats={}
    for r in selected:
        for keys in [('task',),('source_index',),('task','profile'),('task','profile','source_index')]:
            key='|'.join(k+'='+str(r[k]) for k in keys)
            stats.setdefault(key,Counter()).update(episodes=1,frames=r['length'],legal_starts=r['legal_starts'])
    report=dict(matched_raw_episodes=len(raw),verified_candidates=len(rows),verified_video_indices=len(rows)*3,split=split,blocked_seeds=sorted(blocked),qualified=counts,N=N,B=B,T=T,M=M,W=W,tails={t:N[t]%16 or 16 for t in TASKS},samples=sum(N[t]*passes[t] for t in TASKS),old_panel_overlap=len(seeds(chosen)&seeds(old['panel'])))
    report.update(selection_seed=SELECTION_SEED,verified_video_indices=3*(len(rows)+len(excluded)),
                  excluded_plan_only=len(excluded),catalog_size=len(rows)+len(excluded),
                  selected_evidence=Counter(r['task']+'|'+r['evidence'] for r in selected))
    print(report,flush=True)
    save('excluded_plan_only.json',excluded)
    save('candidate_audit.json',rows)
    save('freeze_report.json',dict(report,stats=stats)); save('manifest.json',m)
if __name__=='__main__': main()
