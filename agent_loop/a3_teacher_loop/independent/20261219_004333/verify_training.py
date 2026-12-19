"""Validate the recorded batches and both saved states independently on CPU."""
import json, math
from a3_teacher.train_contract import R,P,M,T,B,W,inputs,read,write
from a3_teacher.interleaved_sampler import InterleavedBatchSampler


def verify_state(folder,step,contract,progress):
    from a3_teacher.exam import strict_check_model
    from a3_teacher.training_precision import precision_marker
    from a3_teacher.training_view import checkpoint_stats,parent_stats_from_checkpoint
    from safetensors import safe_open
    complete=read(folder/'checkpoint_complete.json')
    assert complete['status']=='complete' and complete['step']==step
    assert set(complete['files'])=={str(p.relative_to(folder)) for p in folder.rglob('*') if p.is_file() and p.name!='checkpoint_complete.json'}
    for name,st in complete['files'].items():
        actual=(folder/name).stat()
        assert (actual.st_size,actual.st_mtime_ns)==(st['size'],st['mtime_ns'])
    model=folder/'pretrained_model'
    state=folder/'training_state'
    assert read(state/'training_step.json')['step']==step and checkpoint_stats(model)==parent_stats_from_checkpoint(P)
    from safetensors.numpy import load_file
    for prefix in ('policy_preprocessor','policy_postprocessor'):
        (source,)=P.glob(prefix+'_step_*.safetensors')
        before=load_file(str(source))
        after=load_file(str(model/source.name))
        for feature in ('action','observation.state'):
            for stat in ('mean','std'):
                key=feature+'.'+stat
                assert before[key].shape==after[key].shape and before[key].dtype==after[key].dtype and before[key].tobytes()==after[key].tobytes()
    config=read(model/'train_config.json')
    assert config['optimizer']['type']=='adamw' and config['steps']==T and config['save_freq']==M
    assert (config['seed'],config['num_workers'],config['batch_size'])==(1141919,4,16)
    assert config['scheduler']==dict(type='cosine_decay_with_warmup',num_warmup_steps=W,num_decay_steps=T,peak_lr=5e-5,decay_lr=5e-6)
    with safe_open(state/'rng_state.safetensors',framework='pt',device='cpu') as f:
        assert f.keys() and all(f.get_tensor(k).numel() for k in f.keys())
    moments={'exp_avg':{},'exp_avg_sq':{},'step':{}}
    with safe_open(state/'optimizer_state.safetensors',framework='pt',device='cpu') as f:
        for key in f.keys():
            group,k=key.rsplit('/',1)
            tensor=f.get_tensor(key)
            if k=='step':
                assert tensor.item()==step
            else:
                assert str(tensor.dtype)=='torch.float32'
            moments[k][group]=tuple(tensor.shape)
    assert moments['exp_avg']==moments['exp_avg_sq'] and len(moments['exp_avg'])==155
    assert moments['exp_avg'].keys()==moments['step'].keys()
    scheduler=read(state/'scheduler_state.json')
    assert scheduler['last_epoch']==step and scheduler['base_lrs']==[5e-5]
    expected=5e-6+4.5e-5*(1+math.cos(math.pi*step/T))/2
    assert len(scheduler['_last_lr'])==1 and math.isclose(scheduler['_last_lr'][0],expected,rel_tol=1e-8)
    groups=read(state/'optimizer_param_groups.json')
    assert [g['lr'] for g in groups]==scheduler['_last_lr']
    actual=read(folder/'sampling_progress.json')
    for key,value in progress.items():
        if key!='pending_prefetched_batches':
            assert actual[key]==value,key
    recipe=read(folder/'runtime_recipe.json')
    assert recipe['contract']==contract and recipe['sdpa_installed'] and recipe['fp32_expert']
    assert recipe['resume_step']==(M if folder.parents[1].name=='train_resume' else 0)
    assert recipe['bf16_forwards']==step-recipe['resume_step']
    assert recipe['accelerator']==dict(requested='bf16',actual='bf16',device='cuda',autocast_enabled=True,autocast_dtype='torch.bfloat16')
    assert recipe['scheduler']==dict(policy='full_horizon',warmup_steps=W,decay_steps=T)
    strict=strict_check_model(str(model))
    marker=precision_marker(model)
    assert strict['ok'] and marker['fp32_expert']
    for key in ('expert_projection_dtypes','trainable_dtypes'):
        assert strict['weight_precision'][key]==marker[key]==recipe['weights'][key]=={'torch.float32':155}
    assert marker['adamw_moments']==recipe['adamw_moments']=={k:{'torch.float32':155} for k in ('exp_avg','exp_avg_sq')}
    return dict(step=step,checkpoint=str(model),sampling=actual,strict=strict,precision_marker=marker,scheduler=scheduler,
                actual_adamw_moments={k:len(moments[k]) for k in ('exp_avg','exp_avg_sq')},runtime_recipe=recipe)


def verify(midpoint_only=False):
    m,contract=inputs()
    assert read(R/'train_contract.json')==contract and read(R/'train_manifest.json')==m
    indices={t:[] for t in B}
    for r in sorted(m['selected_episodes'],key=lambda r:r['concatenated_frame_start']):
        indices[r['task']].extend(range(r['concatenated_frame_start'],r['concatenated_frame_end']-49))
    plan=InterleavedBatchSampler(indices,batch_size=16,seed=contract["sampling_seed"],total_steps=T,passes=m['task_interleaving']['passes'],source_ranges=m['source_offsets'],episode_ranges=m['selected_episodes'])
    for task,legal in indices.items():
        queue,=plan.pass_queues[task]
        assert len(queue)==len(set(queue))==len(legal) and set(queue)==set(legal)
    batches=iter(plan)
    original=R/'train'
    resumed=(R/'train_resume').exists() and not midpoint_only
    out=R/'train_resume' if resumed else original
    checks=[]
    discarded=[]
    segments=[(original,M)] if midpoint_only or resumed else [(original,T)]
    if resumed:
        segments.append((out,T))
    for root,upper in segments:
        with (root/'task_interleaving.jsonl').open() as log:
            while plan.consumed_step<upper:
                row=json.loads(next(log))
                meta=plan.consume(len(next(batches)))
                progress=plan.checkpoint_state()
                for key,value in meta.items():
                    assert row[key]==value,(key,meta['step'])
                for key in ('task_samples','task_batches','pass_samples','pass_batches','source_samples','source_task_pass_samples','source_task_profile_pass_samples','consumed_step'):
                    assert row[key]==progress[key],(key,meta['step'])
                assert row['loaded_not_updated_batches']==0
                if meta['step'] in (M,T):
                    checks.append(verify_state(root/'checkpoints'/f"{meta['step']:06d}",meta['step'],contract,progress))
            if upper==T:
                assert not log.read().strip()
            elif resumed:
                for line in log:
                    try:
                        discarded.append(json.loads(line)['step'])
                    except json.JSONDecodeError:
                        discarded.append('truncated')
    if midpoint_only:
        return checks[0]
    assert len(checks)==2 and plan.consumed_samples==contract['task_samples'] and plan.consumed_batches==B
    preflight=read(R/'sampling_check.json')
    assert plan.stage_quotas==preflight['stage_quotas'] and plan.phase_samples==preflight['phase_consumed']
    assert checks[-1]['sampling']['phase_consumed']==read(R/'raw_audit.json')['expected']
    receipt=read(out/'training_receipt.json')
    assert receipt['status']=='complete' and receipt['strict_checkpoint_load'] and receipt['stats_verified']
    assert receipt['training_recipe']==checks[-1]['runtime_recipe'] and receipt['replay']['consumed_step']==T
    result=dict(status='verified',seed=1141919,passes=plan.passes,updates=T,midpoint=M,sampling_seed=plan.seed,samples=sum(plan.consumed_samples.values()),task_samples=plan.consumed_samples,
                task_batches=B,source_samples=plan.source_samples,checkpoints=checks,receipt=receipt,discarded_after_checkpoint=discarded,
                recovery_jobs=[str(s[0]) for s in segments],contract=contract)
    write(R/'training_verified.json',result)
    print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':
    verify()
