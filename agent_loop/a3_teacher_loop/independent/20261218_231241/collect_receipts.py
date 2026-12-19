from capture_plan import O,read,write,now
import sys,zipfile,json,numpy as np,os
R=O.parent; result=[]; passed={}; paths=[];m=[]
for f in sorted(R.glob('l*.log')):
 for line in f.open(errors='replace'):
  if line.startswith('{"ok":'):
   x=json.loads(line);key=x['view'].split('/')[-3];
   if x['ok']:passed[key]=x
for f in sorted(R.glob('*/receipt.json')):
 r=read(f);p=f.parent;name=p.name;v=p/'audit.json';r['audit']=read(v) if v.exists() else {};r['loaded']=passed.get(name,{})
 r['eligible']=bool(r.get('export') and r['audit'].get('checked') and r['loaded'].get('ok') and not r['protected'])
 if r['eligible']:
  x=r['loaded']; assert x['legal_starts']==r['starts'];r['mae_range']=[fn(v for a in x['rgb_mae_uint8'].values() for v in a.values()) for fn in (min,max)]
  assert len(r['frame_mae'])==3 and max(r['frame_mae'].values())<1  # 与 verify 相同，保留渲染差值
  assert max(r['errors'].values())==0 and r['right_drift']==0
  m.append(dict(parent=r['parent'],group=r['parent'],branch=name,model=r['model'],at=r['cut'],chunk=r['chunk_start'],held=r['held'],done=r['done'],raw=str(p),path=x['view'],instruction=r['instruction'],length=r['L'],starts=[0,r['starts']],segments=r['audit'],label='expert_only'))
 print(name,r.get('phase'),r.get('success'),r.get('L'),r.get('starts'),r['eligible']);result.append(r)
for p in [*R.glob('*.log'),*R.glob('*.gpu'),*R.glob('*.json'),*R.glob('*/receipt.json'),*R.glob('*/audit.json'),*O.glob('*.json'),*O.glob('*/meta.json')]:paths.append(p)
report=R/(sys.argv[1]+'.json');write(report,dict(time=now(),branches=result,candidates=m));paths.append(report)
with zipfile.ZipFile(R/(sys.argv[1]+'.zip'),'x',zipfile.ZIP_DEFLATED) as z:
 for p in paths:z.write(p,p.relative_to(R))
