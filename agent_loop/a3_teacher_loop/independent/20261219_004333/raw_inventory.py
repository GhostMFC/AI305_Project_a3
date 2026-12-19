import json, math, random, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
DATA = Path('/data/PROJECT')
TASKS = ('2x5','2x10')
LEVELS = ('basic','medium','advanced')
PHASES = ('normal','pick','lift','transport','place','retreat')
PRE_EVENT = 32

def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def detect(g):
    events = []
    for i, x in enumerate(g.tolist()):
        if (x >= .37 if len(events)%2 else x <= .36):
            events.append(i)
    return events


def segments(events, length):
    # 闭合帧属于抓取，释放帧属于放置。没有后续帧时不虚构撤离。
    out = []
    last = 0
    for k,(close,release) in enumerate(zip(events[::2],events[1::2],strict=True),1):
        for name,end in [('normal',close-PRE_EVENT),('pick',close+1),('lift',close+21),
                         ('transport',release-PRE_EVENT),('place',release+1)]:
            check(last < end <= length,(events,last,end))
            out.append(dict(stage=name,start=last,end=end,pick_no=k,placed_before=5*(k-1)))
            last = end
    if last < length:
        out.append(dict(stage='retreat',start=last,end=length,pick_no=None,placed_before=5*k))
    return out


import csv, av
COURSE = DATA/'datasets/a3_course_v1'
HOME = COURSE/'formal_all_600_each_with_100_home_fixed5_v1'
IMPROVED = COURSE/'course_v1_standard600_home_improved_fixed5_left8'
CSV = Path(__file__).with_name('usable_20261217_141505.csv')


def home_check(r,q,x,i,events,rounds,path):
    z=x['randomization']; seed=x['seed']; plan=[5]*rounds
    expected=(i,seed,z['scenario'],z['profile'],x['frames'],5*rounds)
    check(expected==(r['index'],r['seed'],r['layout'],r['profile'],r['frames'],r['score'])==
          (int(q['index']),int(q['seed']),q['layout'],q['profile'],int(q['frames']),int(q['score'])),(path,i))
    check(x['episode_index']==i and r['success'] and r['right_contacts']==0,(path,i))
    if rounds==4 or path==IMPROVED:
        check(r['grasp_counts']==r['lift_counts']==plan==z.get('grasp_counts',plan) and r['distinct_lifted']==5*rounds,(path,i))
        if 'lift_counts' in q: check(json.loads(q['lift_counts'])==plan,(path,i))
        groups=r['lift_intervals']
        check(sorted(j for h in groups for j in h['cookie_indices'])==list(range(rounds*5)),(path,i))
        for h,c,u in zip(groups,events[::2],events[1::2],strict=True):
            check(len(h['cookie_indices'])==5 and h['start']<u and h['stop']>c,(path,i,h))
    return plan,'lift_intervals' if 'lift_intervals' in r else 'layout_and_command'


def video_index(path,info,e,length,seen):
    result={}
    for cam in ('front','left_wrist','right_wrist'):
        key='observation.images.'+cam; prefix='videos/'+key+'/'
        f=path/info['video_path'].format(video_key=key,chunk_index=e[prefix+'chunk_index'],file_index=e[prefix+'file_index'])
        a,b=[e[prefix+k+'_timestamp']*20 for k in ('from','to')]
        check(abs(b-a-length)<.01 and abs(a-round(a))<.01 and a>=0,(f,a,b,length))
        with av.open(str(f)) as video:
            s=video.streams.video[0]
            check((s.width,s.height,s.average_rate)==(256,256,20) and round(b)<=s.frames,(f,a,b,s.frames))
        check((f,round(a)) not in seen,(f,a)); seen.add((f,round(a)))
        result[cam]=[str(f.relative_to(path)),round(a),round(b)]
    return result


def inventory():
    root = DATA/'datasets'
    course = root/'a3_course_v1'
    paths = [root/'a3-cookie-multi-tasks',course/'formal_all_600_each_with_100_1',course/'formal_standard48_left8']
    paths += [course/f'formal_{t}_{d}_left8' for t in TASKS for d in LEVELS]
    paths.extend([HOME,IMPROVED])
    with CSV.open(encoding='utf-8-sig') as f: candidates=list(csv.DictReader(f))
    allow={(r['source_path'],int(r['episode_id'])):r for r in candidates}
    check(len(allow)==len(candidates)==len({r['seed'] for r in candidates})==2107,CSV)
    videos=set()
    rows, sources, seeds = [], [], set()
    offset = ep_offset = 0
    for si,path in enumerate(paths):
        print('audit',si,path.name,flush=True)
        home=path in (HOME,IMPROVED)
        if home:
            seeds=set()
            m=json.loads((path/'collection_manifest.json').read_text())
            with (path/'episode_audit.csv').open() as f: audit=list(csv.DictReader(f))
        side = [json.loads(x) for x in (path/'a3_episode_metadata.jsonl').read_text().splitlines()]
        info = json.loads((path/'meta/info.json').read_text())
        check(info['fps']==20 and info['total_episodes']==len(side),path)
        ep = pq.read_table(str(path/'meta/episodes')).to_pylist()
        ep.sort(key=lambda x:x['episode_index'])
        data = pq.read_table(str(path/'data'),columns=['index','episode_index','frame_index','action','observation.state'])
        data = data.sort_by([('index','ascending')])
        action = data['action'].combine_chunks().values.to_numpy().reshape(len(data),8)
        check(np.isfinite(action).all() and len(data)==info['total_frames'] and np.array_equal(data['index'].to_numpy(),np.arange(len(data))),path)
        if home: check(len(m['records'])==len(audit)==len(side)==600 and m['frames']==len(data),path)
        state=data['observation.state'].combine_chunks().values.to_numpy().reshape(len(data),8)
        check(np.isfinite(state).all(),path)
        ids,frames = (data[x].to_numpy() for x in ('episode_index','frame_index'))
        sources.append(dict(path=str(path),source_index=si,frame_offset=offset,episode_offset=ep_offset,frames=len(data)))
        end = 0
        for i,(x,y) in enumerate(zip(side,ep,strict=True)):
            z = x['randomization']
            start,end = end,end+x['frames']
            task = z.get('scenario') or z.get('target_layout') or '2x5'
            seed = x['seed']
            check(seed not in seeds and x['success'] and task in TASKS and z['profile'] in LEVELS,(path,i,task))
            seeds.add(seed)
            check((i,start,end)==(y['episode_index'],y['dataset_from_index'],y['dataset_to_index']) and x['task'] in y['tasks'],(path,i,y))
            check(np.all(ids[start:end]==i) and np.array_equal(frames[start:end],np.arange(end-start)),(path,i))
            g = action[start:end,7]
            events = detect(g)
            rounds = 2 if task=='2x5' else 4
            medians = [float(np.median(g[a:b])) for a,b in zip(events[::2],events[1::2])]
            signature = len(events)==2*rounds and all(.26<m<.30 for m in medians)
            reports = z.get('grasp_reports')
            if home:
                plan,evidence=home_check(m['records'][i],audit[i],x,i,events,rounds,path)
            elif task=='2x10' and si in (1,2):
                # 复用课程 Cookie2x10Plan.from_seed 的独立随机流。
                n = random.Random(f'a3-cookie-2x10-first-grasp-v1:{seed}').randrange(10)
                plan, evidence = [n,10-n]*2,'seed_and_command'
            elif task=='2x10':
                plan,evidence = z['grasp_counts'],'grasp_reports'
                check(bool(reports),(path,i))
            else:
                plan,evidence = [5,5],'grasp_reports' if reports else 'layout_and_command'
            fixed = plan==[5]*rounds
            if fixed and reports:
                check([r['lifted'] for r in reports]==plan and all(r['released'] for r in reports),(path,i,reports))
            check(fixed==signature,(path,i,plan,events,medians))
            # 历史 selected 仅表示动作与计划相符；本轮还要核实逐抓实绩。
            actual=None
            if fixed and task=='2x10' and evidence=='grasp_reports':
                check([r['grasp'] for r in reports]==[1,2,3,4],(path,i,reports))
                check(sorted(j for r in reports for j in r['cookies'])==list(range(20)),(path,i))
                for r in reports:
                    heights=np.asarray(r['lift_heights_m'])
                    check(not r['skipped'] and len(r['cookies'])==5 and heights.shape==(5,)
                          and np.isfinite(heights).all() and (heights>0).all(),(path,i,r))
                actual=reports
            elif fixed and task=='2x10' and evidence=='lift_intervals':
                record=m['records'][i]
                actual={k:record[k] for k in ('grasp_counts','lift_counts','lift_intervals','distinct_lifted','score')}
            q=allow.pop((str(path),i),None)
            check(bool(q)==(fixed and si!=1),(path,i,seed))
            if q:
                check((int(q['seed']),q['task'],q['profile'],int(q['frames']),int(q['legal_starts']),q['evidence'],q['use_unique'])==
                      (seed,task,z['profile'],end-start,max(end-start-49,0),evidence,'1'),(q,path,i))
                video=video_index(path,info,y,end-start,videos)
            eligible=bool(q) and (task=='2x5' or actual is not None)
            rows.append(dict(candidate=eligible,in_catalog=bool(q),actual_grasps=actual,
                exclusion='no_actual_grasp_record' if q and not eligible else None,
                video_index=video if q else {},source_path=str(path),source_index=si,dataset_episode_id=i,source_local_episode_id=x['episode_index'],
                teacher_global_episode_id=i if si==0 else None,original_source=x.get('source_dataset'),seed=seed,task=task,level=z['profile'],
                instruction=x['task'],source_start=start,source_end=end,global_start=offset+start,global_episode=ep_offset+i,
                plan=plan,evidence=evidence,selected=fixed,events=events,medians=medians,
                windows=segments(events,end-start) if fixed else []))
        check(end==len(data),path)
        offset += end
        ep_offset += len(ep)
    check(not allow and len(videos)==3*len(candidates),list(allow)[:3])
    return sources,rows


def buckets(rows):
    pools = defaultdict(list)
    for row in rows:
        if not row['selected']:
            continue
        L = row['source_end']-row['source_start']
        # 首选按观测帧标记。末次放置无法起采时，单列覆盖它的最晚合法起点。
        final = row['events'][-1]
        for w in row['windows']:
            end = min(w['end'],L-49)
            if w['stage']=='transport' and w['end']==final-PRE_EVENT and final-PRE_EVENT>L-50:
                end=L-50
            start=w['start']
            if w['stage']=='place' and w['end']==final+1:
                start=min(start,L-50)
            w['legal_starts']=[start,end] if start<end else None
            w['tail_anchor']=start<w['start']
            pools[row['task'],row['level'],w['stage']].extend(range(row['global_start']+start,row['global_start']+end))
    return pools
