"""仅检查本轮进程和已写入回执。"""
import os,time,json
from pathlib import Path
from datetime import datetime
R=Path('/data/PROJECT/runs/independent/20261218_005006')
def load(p):return json.loads(p.read_text())
def lines(p):
    if p.exists():
        for line in p.open():
            if line.endswith('\n'):yield json.loads(line)
boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
def alive(d):
    try:
        stat=Path(f"/proc/{d['pid']}/stat").read_text().rsplit(')',1)[1].split()
        return stat[0]!='Z' and d['boot']==boot and d['host']==os.uname().nodename and str(d['start_ticks'])==stat[19]
    except FileNotFoundError:return False
now=time.time(); info={'time':datetime.now().isoformat(),'process':{},'exits':{},'tests':{}}
for p in R.glob('*_identity.json'):
    d=load(p)
    if 'pid' in d:info['process'][p.stem]=[d['pid'],alive(d),d.get('physical')]
for p in [*R.glob('*_exit.json'),R/'completion_notice.json']:
    if p.exists():info['exits'][p.stem]=str(load(p))[:180]
for path in R.glob('train*/task_interleaving.jsonl'):
    with path.open('rb') as f:
        f.seek(max(0,path.stat().st_size-65536));rows=f.read().splitlines(keepends=True)[1:]
    info[path.parent.name]=[(x['step'],x['task_samples']) for x in [json.loads(l) for l in rows if l.endswith(b'\n')][-4:]]
info['saved']=[str(p.parent.name) for p in R.glob('train*/checkpoints/*/checkpoint_complete.json') if p.parent.name!='last']
for role in ('parent','midpoint','final'):
    rows=list(lines(R/f'screen_{role}.jsonl'));info['tests'][role]=dict(offline=sum(1 for p in R.glob(f'offline_{role}_*.jsonl') for x in lines(p)),valid=sum(x['valid'] for x in rows),invalid=sum(not x['valid'] for x in rows),retry=sum(x['attempt']>1 for x in rows))
events=list(lines(R/'evaluation_resources.jsonl'));ends={x['token']:x['end'] for x in events if x['event']=='finish'}
used=0;last=0
for x in sorted([x for x in events if x['event']=='start'],key=lambda x:x['start']):
    end=ends.get(x['token'],now);used+=max(0,end-max(last,x['start']));last=max(last,end)
if (R/'training_identity.json').exists():used+=load(R/'training_exit.json')['seconds'] if (R/'training_exit.json').exists() else now-load(R/'training_identity.json')['started']
info['seconds']=round(used,2);info['remaining']=round(86400-used,2)
print(json.dumps(info,ensure_ascii=False))
