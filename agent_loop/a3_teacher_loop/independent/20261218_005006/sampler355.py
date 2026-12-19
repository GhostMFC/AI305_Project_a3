"""双任务阶段加权、各一遍、partition_frame 采样器；支持按 completed step 恢复切片。"""
import random
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent))
from a3_teacher.interleaved_sampler import InterleavedBatchSampler

TASKS=('2x5','2x10'); LEVELS=('basic','medium','advanced'); PHASES=('normal','pick','lift','transport','place','retreat')
WEIGHTS=dict(zip(PHASES,(1,1,1,1,1,3)))
PASSES={'2x5':1,'2x10':1}; BATCH=16; SEED=1141919

def largest_remainder(total, weights):
    den=sum(weights.values())
    if total<0 or den<=0 or min(weights.values())<0: raise ValueError('bad quota')
    # 整数余数相同则按阶段名字典序分配，避免浮点舍入改变排序。
    parts={k:divmod(total*v,den) for k,v in weights.items()}
    out={k:v[0] for k,v in parts.items()}
    for k in sorted(out,key=lambda k:(-parts[k][1],str(k)))[:total-sum(out.values())]: out[k]+=1
    return out

def pools(rows):
    p=defaultdict(list)
    for r in rows:
        base=r['global_start']
        for w in r['windows']:
            lr=w.get('legal_starts')
            if lr:
                a,b=lr; p[(r['task'],r['level'],r['source_index'],w['stage'])].extend(range(base+a,base+b))
    flat=[i for v in p.values() for i in v]
    if len(flat)!=len(set(flat)): raise RuntimeError('阶段池起点重复')
    return p

STREAM_SEEDS={}

def _derive(seed,*parts):
    x=seed
    for part in parts:
        for ch in str(part): x=(x*1000003+ord(ch))&0x7fffffff
    STREAM_SEEDS['|'.join(map(str,parts))]=x
    return x

def build_task_indices(rows, pass_index, task):
    p=pools(rows); out=[]; quotas={}
    keys=sorted({(t,d,s) for t,d,s,_ in p if t==task})
    for t,d,s in keys:
        stage_pools={stage:p.get((t,d,s,stage),[]) for stage in PHASES}
        natural=sum(map(len,stage_pools.values()))
        weighted={stage:len(stage_pools[stage])*WEIGHTS[stage] for stage in PHASES}
        q=largest_remainder(natural,weighted)
        quotas[f'{t}|{d}|{s}|{pass_index+1}']=q
        local=[]
        for stage in PHASES:
            pool=stage_pools[stage]; n=q[stage]
            if n and not pool: raise RuntimeError((t,d,s,stage,n))
            full,rest=divmod(n,len(pool)) if pool else (0,0)
            local.extend(pool*full)
            if rest: local.extend(random.Random(_derive(SEED,t,d,s,pass_index,stage,'remainder')).sample(pool,rest))
        random.Random(_derive(SEED,t,d,s,pass_index,'partition_frame')).shuffle(local)
        out.extend(local)
    random.Random(_derive(SEED,task,pass_index,'task_merge')).shuffle(out)
    return out,quotas

def make_sampler(rows,sources,episode_ranges,start_step=0):
    # 构造期直接传每任务真实合法起点全集；InterleavedBatchSampler 内部生成加权 pass 队列。
    p=pools(rows)
    task_indices={}
    for t in TASKS:
        values=sorted({i for (task,level,source,stage),pool in p.items() if task==t for i in pool})
        expected=sum(len(pool) for key,pool in p.items() if key[0]==t)
        if len(values)!=expected:
            raise RuntimeError(f'{t} 合法起点跨阶段重复: {len(values)} != {expected}')
        task_indices[t]=values
    return InterleavedBatchSampler(task_indices,batch_size=BATCH,seed=SEED,passes=PASSES,
                                   start_step=start_step,source_ranges=sources,
                                   episode_ranges=episode_ranges)
