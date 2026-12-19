import json, os
from collections import Counter
from pathlib import Path
from sampler355 import SEED, PASSES, BATCH, WEIGHTS

if not __debug__:
    raise RuntimeError('run without -O')
os.environ.update(HF_HUB_OFFLINE='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
R=Path('/data/PROJECT/runs/independent/20261219_004333')
P=R.parent/'20261218_005006/train/checkpoints/043691/pretrained_model'
MANIFEST=R/'manifest.json'
PANEL=R/'panel_manifest.json'

def read(path):
    return json.loads(path.read_text())

def write(path,value):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    tmp.replace(path)

def schedule(m):
    cfg=m['task_interleaving']
    assert m['independent_selection']=='mixed768_20261219_004333'
    assert m['selection_seed']==123 and cfg['seed']==SEED and cfg['passes']==PASSES and cfg['batch_size']==BATCH
    assert cfg['shuffle']=='partition_frame' and cfg['stage_weights']==list(WEIGHTS.values())
    rows=m['selected_episodes']
    assert Counter((r['task'],r['profile']) for r in rows)=={(t,l):128 for t in PASSES for l in ('basic','medium','advanced')}
    assert len({r['seed'] for r in rows})==768 and sum(r['source_index']==10 for r in rows)==528
    assert len(m['selected_episode_indices'])==len(set(m['selected_episode_indices']))==768
    offsets=m['source_offsets']
    assert len(offsets)==len(m['episodes'])==11
    frame=episode=0
    for i,(s,e) in enumerate(zip(offsets,m['episodes'])):
        assert (s['source_index'],s['path'],s['frame_offset'],s['episode_offset'],s['frames'])==(i,e['path'],frame,episode,e['frame_count'])
        frame+=e['frame_count']; episode+=e['episode_count']
    for r in rows:
        i=r['source_index']; s=offsets[i]
        assert 0<=i<len(offsets) and 0<=r['dataset_episode_id']<m['episodes'][i]['episode_count']
        assert r['profile']==r['level'] and r['source_path']==s['path']
        assert r['global_start']==r['concatenated_frame_start']==s['frame_offset']+r['source_start']
        assert r['concatenated_frame_end']==s['frame_offset']+r['source_end']
        assert r['legal_starts']==r['source_end']-r['source_start']-49>0
    assert set(cfg['tasks'])==set(PASSES)
    assert sorted(m['selected_episode_indices'])==sorted(sum(cfg['tasks'].values(),[]))
    for t in PASSES:
        assert sorted(cfg['tasks'][t])==sorted(offsets[r['source_index']]['episode_offset']+r['dataset_episode_id'] for r in rows if r['task']==t)
    n={t:sum(r['legal_starts'] for r in rows if r['task']==t) for t in PASSES}
    batches={t:((n[t]+BATCH-1)//BATCH)*p for t,p in PASSES.items()}
    total=cfg['total_steps']; mid,end=cfg['save_steps']; warmup=cfg['warmup_steps']
    assert total==sum(batches.values())==end and mid==(total+1)//2 and warmup==(total+39)//40
    return mid,total,warmup,batches,{t:n[t]*p for t,p in PASSES.items()}

M,T,W,B,TOTALS=schedule(read(MANIFEST))
OPTIONS=dict(current_stage='S1-A',batch_size=BATCH,seed=1141919,workers=4,old_ratio=0.0,lr=5e-5,
             warmup_steps=W,decay_steps=T,decay_lr=5e-6,fp32_expert=True,
             accelerator_mixed_precision='bf16',save_freq=M,replay_shuffle='partition_frame')

def check_isolation(m,document):
    panel=document['panel']
    assert set(panel)==set(PASSES)
    seeds=[]
    for groups in panel.values():
        assert set(groups)=={'basic','medium','advanced'}
        for values in groups.values():
            assert values==list(range(10)) and all(type(x) is int for x in values)
            seeds.extend(values)
    history=set(range(22000,22030))|set(range(22050,22060))|set(range(210000,210005))|set(range(210100,210105))
    inventory=read(Path('/data/PROJECT/runs/phase_cpu/20261215_233046/index_20261215_233046.json'))
    train={r['seed'] for r in m['selected_episodes']}
    assert train.isdisjoint(history) and train.isdisjoint(seeds)
    assert set(seeds).isdisjoint(history|{r['seed'] for r in inventory})

def admission():
    from .training_view import parent_stats_from_checkpoint
    from .course_manifest import validate_course_sources,validate_manifest
    parent=read(R/'parent_verified.json'); strict=parent['strict']; st=(P/'model.safetensors').stat()
    assert parent['checkpoint']==str(P) and strict['ok'] and parent['stats']==parent_stats_from_checkpoint(P)
    assert (st.st_size,st.st_mtime_ns)==(strict['weights_size'],strict['weights_mtime_ns'])
    raw=MANIFEST.read_bytes(); st_manifest=MANIFEST.stat(); m=json.loads(raw)
    validate_manifest(m); validate_course_sources(m,'S1-A')
    assert schedule(m)==(M,T,W,B,TOTALS)
    panel=PANEL.read_bytes()
    check_isolation(m,json.loads(panel))
    return m,dict(parent_checkpoint=str(P),manifest_size=st_manifest.st_size,manifest_mtime_ns=st_manifest.st_mtime_ns,
                  panel_mtime_ns=PANEL.stat().st_mtime_ns,
                  selection_seed=123,screen_steps=1700,training=OPTIONS,sampling_seed=SEED,steps=T,save_steps=[M,T],task_samples=TOTALS,task_batches=B,optimizer='AdamW',sdpa=True,update_origin=0)

def inputs():
    m,contract=admission()
    check=read(R/'sampling_check.json')
    assert check['status']=='passed' and check['contract']==contract
    assert check['task_consumption']==TOTALS and check['batches']==B and check['steps']==T
    return m,contract
