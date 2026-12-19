"""只读历史隔离计划，逐批核验 CPU 读取；不签批，不创建新清单。"""
from pathlib import Path
from collections import Counter
from bisect import bisect_right
import time,json,os
from a3_teacher.recovery_data import _verify_batch,_prepare,open_dataset,read,RUN,PARENT
assert os.environ['CUDA_VISIBLE_DEVICES']==''
start=time.monotonic()
root=Path('/data/PROJECT/runs/agent_loop/recovery/20261219_002245/quarantine_20261219_011506_109074')
m=read(root/'manifest.json'); p=read(root/'plan.json')
assert m['old_manifest']==str(RUN/'manifest.json') and m['parent_checkpoint']==str(PARENT)
old=read(RUN/'manifest.json'); sources=old['source_offsets']; base=sum(s['frames'] for s in sources)
assert sources==m['source_offsets'] and p['new_start']==base and not p['ordinary_indices']
selected={(r['source_index'],r['dataset_episode_id']):r for r in old['selected_episodes']}
rows=m['corrections']
assert len(selected)==940 and len(rows)==6 and {r['environment_seed'] for r in rows}.isdisjoint(r['seed'] for r in selected.values())
assert {(r['environment_seed'],r['branch_type']) for r in rows}=={(s,b) for s in (84190000,84190001,84190002) for b in ('near','far')}
assert all(not r.get('approval_id') for r in rows)
prepared=_prepare(rows,base); offsets=[r['offset'] for r in prepared]
assert offsets==[r['offset'] for r in rows]
print(json.dumps(dict(root=str(root),old_count=len(selected),offsets=offsets)),flush=True)
ds=open_dataset([s['path'] for s in sources]+[r['dataset_path'] for r in prepared],len(sources))
assert ds._offsets==[s['frame_offset'] for s in sources]+offsets and ds._lengths==[s['frames'] for s in sources]+[r['expert_suffix_length'] for r in prepared]
counts=Counter(); seen=set(); assert len(p['batches'])==40
for i,batch in enumerate(p['batches']):
    assert len(batch)==16 and len(set(batch))==16 and seen.isdisjoint(batch)
    for idx in batch:
        if idx>=base:
            r=prepared[bisect_right(offsets,idx)-1]
            assert 0<=idx-r['offset']<=min(r['expert_suffix_length'],r['recovery_end_step']-r['branch_step'])-50
            counts[r['branch_id']]+=1
    result=_verify_batch(ds,batch,sources,prepared,selected)
    seen.update(batch)
    print(json.dumps(dict(batch=i,**result)),flush=True)
print(json.dumps(dict(samples=len(seen),corrections=sum(counts.values()),old=len(seen)-sum(counts.values()),by_branch=counts,seconds=time.monotonic()-start,approval=False,training=False)),flush=True)
