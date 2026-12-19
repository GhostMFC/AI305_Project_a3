"""从原始动作独立重建合法起点、阶段和单遍配额。"""
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from a3_teacher.train_contract import R,B,T,M,W,TOTALS,write


def audit(m,sampler):
    weights=dict(normal=1,pick=1,lift=1,transport=1,place=1,retreat=1)
    tasks=('2x5','2x10')
    assert sampler.weights==weights and sampler.seed==1141919 and sampler.batch_size==16
    assert sampler.passes==dict.fromkeys(tasks,1) and set(sampler.pass_queues)==set(tasks)
    rows=m['selected_episodes']
    assert Counter((r['task'],r['profile']) for r in rows)=={(t,d):128 for t in tasks for d in ('basic','medium','advanced')}
    assert len({r['seed'] for r in rows})==len({(r['source_path'],r['dataset_episode_id']) for r in rows})==len(rows)
    by_index={}; counts=defaultdict(Counter); probes={}; offset=0
    # 首批偶尔可能只含一个来源，沿正式交错顺序找到首个混源满批。
    for step in range(T):
        batch=sampler.planned_batch(step)[1]
        if len(batch)==16 and len({sampler.phase_by_index[i][2] for i in batch})>1:
            wanted=set(batch); break
    else:
        raise ValueError('未找到真实混源批次')
    for si,source in enumerate(m['source_offsets']):
        assert source['source_index']==si and source['frame_offset']==offset
        offset+=source['frames']
        selected=[r for r in rows if r['source_index']==si]
        if not selected: continue
        # 先按原始帧号排序，独立定位每集边界。
        table=pq.read_table(str(Path(source['path'])/'data'),columns=['index','episode_index','action','observation.state']).sort_by('index')
        assert np.array_equal(table['index'].to_numpy(),np.arange(source['frames']))
        actions=np.stack(table['action'].to_numpy()); ids=table['episode_index'].to_numpy()
        assert actions.shape==(source['frames'],8)
        edges=np.r_[0,np.flatnonzero(ids[1:]!=ids[:-1])+1,len(ids)]
        bounds={int(ids[a]):(int(a),int(b)) for a,b in zip(edges,edges[1:])}
        assert len(bounds)==len(edges)-1
        for r in selected:
            a,b=bounds[r['dataset_episode_id']]; task=r['task']; d=r['profile']; n=max(b-a-49,0)
            assert (a,b,source['path'],d,n)==(r['source_start'],r['source_end'],r['source_path'],r['level'],r['legal_starts'])
            base=source['frame_offset']+a
            assert base==r['global_start']==r['concatenated_frame_start'] and base+b-a==r['concatenated_frame_end']
            assert np.isfinite(actions[a:b]).all()
            events=[]
            for i,x in enumerate(actions[a:b,7]):
                if (float(x)>=.37 if len(events)%2 else float(x)<=.36): events.append(i)
            assert events==r['events'] and len(events)==(4 if task=='2x5' else 8)
            if task=='2x10': assert r['plan']==[5]*4
            labels=['normal']*(b-a); prev=0
            for c,u in zip(events[::2],events[1::2]):
                assert prev<=c-32<=c+1<=c+21<=u-32<u+1<=b-a
                for l,h,k in [(c-32,c+1,'pick'),(c+1,c+21,'lift'),(c+21,u-32,'transport'),(u-32,u+1,'place')]:
                    labels[l:h]=[k]*(h-l)
                prev=u+1
            labels[prev:]=['retreat']*(b-a-prev)
            labels=labels[:n]
            anchor=n>0 and events[-1]-32>=n
            if anchor: labels[-1]='place'
            anchors=[w for w in r['windows'] if w['tail_anchor']]
            assert len(anchors)==int(anchor) and (not anchor or (anchors[0]['stage']=='place' and anchors[0]['legal_starts']==[n-1,n]))
            counts[si,task,d].update(labels)
            for j,k in enumerate(labels):
                idx=base+j
                assert idx not in by_index and sampler.phase_by_index[idx]==(task,d,si,k),(si,r['dataset_episode_id'],j)
                by_index[idx]=(si,task,d,k)
                if idx in wanted:
                    probes[idx]=(actions[a+j:a+j+50].copy(),np.asarray(table['observation.state'][a+j].as_py()),r['instruction'])
    assert by_index.keys()==sampler.phase_by_index.keys() and probes.keys()==wanted
    expected=Counter(); natural=Counter(); coverage=[]; totals=Counter(); grouped={}
    for (si,t,d),cnt in counts.items():
        total=sum(cnt.values()); totals[t]+=total; natural.update(cnt)
        weighted={k:v*cnt[k] for k,v in weights.items()}; den=sum(weighted.values())
        q={k:total*v//den for k,v in weighted.items()}
        for k in sorted(weights,key=lambda k:(-(total*weighted[k]%den),k))[:total-sum(q.values())]: q[k]+=1
        grouped[f'{t}|{d}|{si}|1']=q
        for k,v in q.items(): expected[f'{si}|{t}|{d}|1|{k}']=v
    assert grouped==sampler.stage_quotas and totals==TOTALS,(totals,TOTALS)
    batches={t:(totals[t]+15)//16 for t in tasks}
    assert batches==B and sum(batches.values())==T and M==(T+1)//2 and W==(T+39)//40
    actual=Counter()
    for t in tasks:
        queue,=sampler.pass_queues[t]; n=totals[t]; freq=Counter(queue)
        assert len(queue)==len(freq)==n and all(v==1 for v in freq.values())
        for p in (1,'all'):
            coverage.append([t,p,n,len(queue),len(freq),len(queue)-len(freq),n-len(freq),(n%16 or 16) if p==1 else None])
        for idx,num in freq.items():
            si,task,d,k=by_index[idx]; assert task==t
            actual[f'{si}|{t}|{d}|1|{k}']+=num
        # 整轮重复后，余数无放回，每个起点的消费只能相差一次。
        for idx,(si,task,d,k) in by_index.items():
            if task!=t: continue
            full,rem=divmod(expected[f'{si}|{t}|{d}|1|{k}'],counts[si,t,d][k])
            assert full<=freq[idx]<=full+bool(rem)
    assert actual==expected
    cursors=Counter()
    for i in range(T):
        t='2x5' if (i+1)*batches['2x5']//T>i*batches['2x5']//T else '2x10'
        j=cursors[t]; cursors[t]+=1
        assert sampler.planned_batch_with_pass(i)==(t,1,tuple(sampler.pass_queues[t][0][16*j:16*j+16]))
    assert cursors==batches and len({by_index[x][0] for x in probes})>1
    write(R/'raw_audit.json',dict(natural=natural,expected=+expected,coverage=coverage,legal=len(by_index),totals=totals,batches=batches,
        weights=weights,loader_seed=1141919+7000003,mixed_batch_step=step,derive='x=1141919, for each character of ordered parts x=(1000003*x+ord(ch)) & 0x7fffffff; sampler355.build_task_indices'))
    return step,probes
