"""双任务单遍 CPU 验收：核对冻结 manifest、采样证据并验证真实 DataLoader。绝不启动训练。"""
import json,sys,os
from collections import Counter
from pathlib import Path
os.environ.update(CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
HERE=Path(__file__).parent; sys.path.insert(0,str(HERE))
from sampler355 import make_sampler,PASSES,SEED,STREAM_SEEDS
from a3_teacher.train_contract import R,P,M,T,W,B,TOTALS,admission,write
SAMPLING=R/'sampling'

def _loader(sources,rows,sampler,workers=2):
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig  # register draccus choice
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.datasets.factory import resolve_delta_timestamps
    from a3_teacher.course_train import _CumulativeDataset
    from a3_teacher.training_view import parent_stats_from_checkpoint
    policy=PreTrainedConfig.from_pretrained(str(P)); stats=parent_stats_from_checkpoint(P)
    datasets=[]
    for s in sources:
        root=Path(s['path']); meta=LeRobotDatasetMetadata(root.name,root=root)
        ds=LeRobotDataset(root.name,root=root,delta_timestamps=resolve_delta_timestamps(policy,meta),video_backend='pyav',tolerance_s=1e-4)
        if len(ds)!=s['frames']: raise RuntimeError(('dataset length',s['source_index'],len(ds),s['frames']))
        datasets.append(ds)
    class Common(_CumulativeDataset):
        def __getitem__(self,index):
            x=super().__getitem__(index)
            for key in self.disabled_features: x.pop(key+'_is_pad',None)
            return x
    ds=Common(datasets,['S1-A']*len(datasets),stats,required_features=set(policy.input_features)|set(policy.output_features))
    if ds._offsets!=[s['frame_offset'] for s in sources]: raise RuntimeError('DataLoader source offsets mismatch')
    return torch.utils.data.DataLoader(ds,batch_sampler=sampler,num_workers=workers,generator=torch.Generator().manual_seed(SEED+7000003),prefetch_factor=2)

def main():
    if not __debug__: raise RuntimeError('预检必须启用 Python 断言')
    SAMPLING.mkdir(parents=True,exist_ok=True); R.mkdir(parents=True,exist_ok=True)
    m,contract=admission()
    sources=m['source_offsets']; rows=m['selected_episodes']
    sampler=make_sampler(rows,sources,rows)
    assert sampler.total_steps==T and sampler.batch_counts==B
    tails={t:[len(q)%16 or 16 for q in sampler.pass_queues[t]] for t in PASSES}
    assert tails=={t:[TOTALS[t]//n%16 or 16]*n for t,n in PASSES.items()}
    from raw_check import audit
    mixed_step,samples=audit(m,sampler)
    loader=_loader(sources,rows,sampler,workers=2); it=iter(loader)
    for _ in range(mixed_step):
        skipped=next(it); sampler.consume(len(skipped['action']))
    batch=next(it)
    if tuple(batch['action'].shape)!=(16,50,8) or batch['action_is_pad'].any(): raise RuntimeError('action shape/padding')
    if tuple(batch['observation.state'].shape[-2:])!=(1,8): raise RuntimeError(('state',batch['observation.state'].shape))
    for cam in ('front','left_wrist','right_wrist'):
        if tuple(batch['observation.images.'+cam].shape[-3:])!=(3,256,256): raise RuntimeError(('image',cam,batch['observation.images.'+cam].shape))
    import numpy as np
    for j,idx in enumerate(sampler.planned_batch(mixed_step)[1]):
        raw,state,instruction=samples[idx]
        assert np.array_equal(batch['action'][j].numpy(),raw) and batch['task'][j]==instruction
        assert np.array_equal(batch['observation.state'][j,0].numpy(),state)
    for cam in ('front','left_wrist','right_wrist'):
        assert batch['observation.images.'+cam].isfinite().all()
    sampler.consume(len(batch['action']))
    probes=0
    for si in sorted({r['source_index'] for r in rows}):
        rr=next(r for r in rows if r['source_index']==si)
        x=loader.dataset[rr['global_start']]
        if tuple(x['action'].shape)!=(50,8) or x['action_is_pad'].any() or tuple(x['observation.state'].shape)!=(1,8): raise RuntimeError(('probe',si))
        if any(tuple(x['observation.images.'+c].shape)!=(3,256,256) for c in ('front','left_wrist','right_wrist')): raise RuntimeError(('probe image',si))
        probes+=1
    for r in rows:
        ds=loader.dataset.datasets[r['source_index']]
        i=r['dataset_episode_id']
        assert (ds.meta.episodes['dataset_from_index'][i],ds.meta.episodes['dataset_to_index'][i])==(r['source_start'],r['source_end'])
    del it,loader,sampler
    full=make_sampler(rows,sources,rows)
    resumed=make_sampler(rows,sources,rows,start_step=M)
    assert len(resumed)==T-M
    unique={t:set() for t in PASSES}; suffix=iter(resumed)
    for step,batch in enumerate(full,1):
        if step>M:
            assert next(suffix)==batch
            resumed.consume(len(batch))
        meta=full.consume(len(batch)); unique[meta['task']].update(batch)
        if step in (M,T):
            assert full.checkpoint_state(expected_step=step)==resumed.checkpoint_state(expected_step=step)
    assert full.consumed_samples==TOTALS and full.consumed_batches==B
    expected=Counter()
    for group,quotas in full.stage_quotas.items():
        task,level,source,pass_no=group.split('|')
        count=sum(r['legal_starts'] for r in rows if (r['task'],r['profile'],str(r['source_index']))==(task,level,source))
        assert sum(quotas.values())==count
        for phase,n in quotas.items():
            expected[f'{source}|{task}|{level}|{pass_no}|{phase}']=n
    assert Counter(full.phase_samples)==+expected
    recovery=dict(consumed_step=M,remaining_steps=T-M,first_remaining=resumed.planned_batch_with_pass(M)[:2],
                  prefetch_policy=full.checkpoint_state()['prefetch_policy'])
    assert admission()==(m,contract)
    report=dict(status='passed',contract=contract,manifest_size=contract['manifest_size'],manifest_mtime_ns=contract['manifest_mtime_ns'],
                training_started=False,episodes=len(rows),passes=PASSES,steps=T,batches=B,tails=tails,task_consumption=full.consumed_samples,
                unique_coverage={t:len(v) for t,v in unique.items()},source_consumption=full.source_samples,
                source_task_profile_pass_consumption=full.profile_samples,stage_quotas=full.stage_quotas,phase_consumed=full.phase_samples,
                probes=probes,dataloader_workers=2,resume_slice=recovery,mixed_batch_step=mixed_step,
                seed=SEED,loader_seed=SEED+7000003,stream_seeds=STREAM_SEEDS)
    write(SAMPLING/'resume_slice.json',recovery)
    write(SAMPLING/'sampling_check.json',report)
    write(R/'sampling_check.json',report)
    print(json.dumps(contract,ensure_ascii=False))
if __name__=='__main__': main()
