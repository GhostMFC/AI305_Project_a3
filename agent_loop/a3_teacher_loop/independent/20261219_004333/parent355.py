import sys,json,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
os.environ.update(CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',OMP_NUM_THREADS='2')
from a3_teacher.exam import strict_check_model
from a3_teacher.training_view import checkpoint_stats,parent_stats_from_checkpoint
from lerobot.policies.factory import make_pre_post_processors
from lerobot.configs.policies import PreTrainedConfig
if not __debug__: raise RuntimeError('run without -O')
R=Path('/data/PROJECT/runs/independent/20261219_004333')
r=R.parent/'20261218_005006'
j=r/'train'
p=j/'checkpoints/043691/pretrained_model'
assert (j/'checkpoints/last').resolve()==p.parent
# 逐项核实终点回执中的文件大小和修改时间
mark=json.loads((p.parent/'checkpoint_complete.json').read_text());assert mark['step']==43691
for name,meta in mark['files'].items():
 s=(p.parent/name).stat();assert (s.st_size,s.st_mtime_ns)==(meta['size'],meta['mtime_ns']),name
def read(f):return json.loads(f.read_text())
t=read(r/'training_verified.json');v=read(r/'verification.json');a=read(j/'training_receipt.json');last=t['checkpoints'][-1]
assert v==read(r/'verification_20261218_111100_797416.json') and t['status']==v['status']=='verified'
assert a==t['receipt'] and a['status']=='complete' and a['strict_checkpoint_load'] and a['stats_verified']
assert Path(a['checkpoint']).resolve()==p and last['checkpoint']==v['models']['final']==str(p) and t['updates']==last['step']==a['replay']['batches']==43691
s=(p/'model.safetensors').stat();assert (s.st_size,s.st_mtime_ns)==(last['strict']['weights_size'],last['strict']['weights_mtime_ns'])
c=read(p/'config.json');assert c['type']=='smolvla' and c['chunk_size']==c['n_action_steps']==50 and c['freeze_vision_encoder'] and c['train_expert_only']
assert sorted(i['shape'] for i in c['input_features'].values())==[[3,256,256]]*3+[[8]] and c['output_features']['action']['shape']==[8]
m=read(p/'a3_training_precision.json');assert m['fp32_expert'] and all(x=={'torch.float32':155} for x in [m['trainable_dtypes'],m['expert_projection_dtypes'],m['adamw_moments']['exp_avg'],m['adamw_moments']['exp_avg_sq']])
e=v['processor_evidence'];assert checkpoint_stats(p)==e['statistics']['final']==e['statistics']['parent']
for name,val in e['configs']['final'].items():assert read(p/name)==val
strict=strict_check_model(str(p));print(strict.get('error'));assert strict['ok'] and strict['weight_precision']['expert_projection_dtypes']=={'torch.float32':155}
cfg=PreTrainedConfig.from_pretrained(str(p));cfg.device='cpu'
pre,post=make_pre_post_processors(cfg,pretrained_path=str(p),preprocessor_overrides={'device_processor':{'device':'cpu'}})
with (R/'parent_verified.json').open('x') as f:json.dump(dict(checkpoint=str(p),strict=strict,stats=parent_stats_from_checkpoint(p),config=c,precision=m,processor_steps=[len(pre.steps),len(post.steps)],receipt=str(j/'training_receipt.json'),update_origin=0),f,default=str,indent=2)
print('verified',p)
