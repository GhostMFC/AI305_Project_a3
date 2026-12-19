"""正式课程仅对标准固定五块示范加权，按来源和任务保留起点总量。"""
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import median
from .phase_config_20261215_2327 import WINDOW, phase_weights


def labels(g, rounds):
    events = []
    for i, x in enumerate(g):
        if (x >= .37 if len(events) % 2 else x <= .36):
            events.append(i)
    if len(events) != 2 * rounds:
        raise ValueError('固定五块轨迹的开合次数异常')
    result = ['normal'] * (len(g) - 49)
    previous = -1
    for c, r in zip(events[::2], events[1::2]):
        if c-WINDOW <= previous or c+21 >= r-WINDOW or not .26 < median(g[c:r]) < .30:
            raise ValueError('夹持平台或阶段边界异常')
        # 保留末次释放的最晚合法起点。
        for start, end, name in ((c-WINDOW, c+1, 'pick'), (c+1, c+21, 'lift'),
                                 (c+21, r-WINDOW, 'transport'),
                                 (min(r-WINDOW, len(g)-50), r+1, 'place')):
            for s in range(start, min(end, len(result))):
                result[s] = name
        previous = r
    for s in range(previous+1, len(result)):
        result[s] = 'retreat'
    return result


def phase_index(manifest, starts, ends):
    import pyarrow.parquet as pq
    tags, excluded = {}, set()
    episode = 0
    for source, row in enumerate(manifest['episodes']):
        if row['stage'] not in ('S1-A', 'S1-B', 'S2'):
            episode += row['episode_count']
            continue
        root = Path(row['path'])
        side = [json.loads(l) for l in (root/'a3_episode_metadata.jsonl').read_text(encoding='utf-8').splitlines()]
        data = pq.read_table(str(root/'data'), columns=['index','action','episode_index','frame_index']).sort_by('index')
        if len(side) != row['episode_count'] or len(data) != row['frame_count']:
            raise ValueError('阶段索引源计数不符')
        offset = starts[episode]
        for i, meta in enumerate(side):
            lo, hi = starts[episode], ends[episode]
            episode += 1
            part = data.slice(lo-offset, hi-lo)
            if (hi-lo != meta['frames'] or not meta['success'] or part['episode_index'].to_pylist() != [i]*(hi-lo)
                    or part['frame_index'].to_pylist() != list(range(hi-lo))):
                raise ValueError(f'轨迹身份或成功记录不符 {root} {i}')
            z = meta['randomization']
            task = z.get('scenario') or z.get('target_layout') or '2x5'
            if task not in ('2x5','2x10'):
                raise ValueError('非标准任务')
            if task == '2x10':
                if 'grasp_counts' in z:
                    fixed = z['grasp_counts'] == [5]*4
                elif root.name.startswith('formal_std48_') or root.name in ('formal_standard48_left8', 'formal_all_600_each_with_100_1'):
                    fixed = random.Random(f"a3-cookie-2x10-first-grasp-v1:{meta['seed']}").randrange(10)==5
                else:
                    raise ValueError('缺少固定五块证据')
                if not fixed:
                    excluded.add(episode-1)
                    continue
            rounds = 2 if task == '2x5' else 4
            reports = z.get('grasp_reports')
            if reports and ([x['lifted'] for x in reports] != [5]*rounds or not all(x['released'] for x in reports)):
                raise ValueError('实际抓取报告冲突')
            names = labels([a[7] for a in part['action'].to_pylist()], rounds)
            tags.update((lo+j, ((source,task,z['profile']), name)) for j,name in enumerate(names))
    return tags, excluded


def reweight(queue, tags, values, rng):
    # 同来源、任务和难度内按起点数乘权重。等权保持原顺序。
    weights = phase_weights(values)
    if len(set(weights.values())) == 1:
        return queue
    groups = defaultdict(lambda: defaultdict(list))
    for index in queue:
        if index in tags:
            group, name = tags[index]
            groups[group][name].append(index)
    draws = {}
    for group, pools in groups.items():
        size = sum(map(len, pools.values()))
        scale = max(weights[k] for k in pools)
        mass = {k:len(p)*(weights[k]/scale) for k,p in pools.items()}
        target = {k:size*m/sum(mass.values()) for k,m in mass.items()}
        counts = {k:int(x) for k,x in target.items()}
        for k in sorted(counts,key=lambda k:counts[k]-target[k])[:size-sum(counts.values())]:
            counts[k] += 1
        result = []
        for k,pool in pools.items():
            full, rest = divmod(counts[k],len(pool))
            result.extend(pool*full + rng.sample(pool,rest))
        rng.shuffle(result)
        draws[group] = iter(result)
    return [next(draws[tags[i][0]]) if i in tags else i for i in queue]
