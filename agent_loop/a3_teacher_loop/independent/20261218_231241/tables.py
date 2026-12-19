from pathlib import Path
import json,zipfile
P=Path(__file__).parent
z=zipfile.ZipFile(P/'receipts.zip');read=lambda f:json.loads(z.read(f));rows=read('receipts.json')['branches']
lines=['# 分支、事件与加载明细','', '所有时间均为零基动作前编号。末状态 end 已经执行 end 个动作。— 表示未观测到或不适用，非补帧。','', '## 学生轨迹（未干预）','','|seed / 顺序|接触|闭合|抬升|运输|触盒|释放|核对状态|基线|瞬增|整轮增量|列|抬升 ID|新增 ID|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|']
def add(*a):lines.append('|'+'|'.join('—' if x is None else str(x) for x in a)+'|')
def event(key,x):add(key,x['touch'],x['c'],x['lift'],x['transport'],x['hit'],x['r'],x['end'],len(x['base']),x['jump'],x['net'],x['cols'],x['held'],x['new'])
for i in range(6):
 for j,x in enumerate(read(f'scan{i}.json')):event(f'{83124100+i} / {j+1}',x)
lines+=['','## 分支状态和候选判定','','|分支|动作前 / 块起点|已交 / 持有|最大物理误差|接管|终止阶段|官方成功 / 安全停|盒内|首步关节最大差 rad|首步夹爪差|右臂漂移|L|理论起点|加载通过 / 候选|','|---|---|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|---|']
for r in rows:
 d=r.get('first_delta',[0]*8);add(r['branch'],str(r['cut'])+' / '+str(r['chunk_start']),f"{len(r['done'])} / {len(r['held'])}",max(r['errors'].values()),r['takeover'],r.get('phase'),f"{r.get('success')} / {r.get('safety')}",r.get('cookies_in_target'),round(max(d[:7]),6),round(d[7],6),r.get('right_drift'),r.get('L'),r.get('starts'),f"{bool(r['loaded'])} / {r['eligible']}")
lines+=['','## 候选抽样证据','','|分支|恢复段|普通段|抽查起点|首帧回放最大 RGB MAE|H264 抽查 MAE 范围（0–255）|','|---|---|---|---|---:|---|']
for r in rows:
 if r['eligible']:add(r['branch'],r['audit']['recovery'],r['audit']['ordinary'],r['loaded']['indices'],max(r['frame_mae'].values()),[round(v,5) for v in r['mae_range']])
lines+=['','## 纠正路径（含只作物理核对的学生前缀）','',lines[6],lines[7]]
for r in rows:
 for j,x in enumerate(r.get('rounds',[])):event(r['branch']+' / '+str(j+1),x)
lines+=['','## 旧档案复查','', '按历史 events 顺序编号，完整路径保留在回执包 history.json。','', '|编号 / 档案|闭合|释放|瞬增|整轮增量|持续抬升 ID（仅高度筛查）|终止成功|','|---|---:|---:|---:|---:|---|---|']
for i,a in enumerate(read('history.json')):
 for x in a['rounds']:add(str(i)+' / '+a['path'].split('/')[7]+' / '+a['path'].split('/')[-2],x['c'],x['r'],x['jump'],x['net'],x['lift'],x['terminal'])
lines+=['','## GPU 现场快照','', '每项为物理编号、已用 MiB、空闲 MiB、利用率 %。时间按上海。','']
for f in sorted(z.namelist()):
 if f.endswith('.launch.json'):
  a=read(f);lines.extend([f"**{a['start']} 采集 PID {a['pid']}，选卡 {a['selected']}**",'```',a['gpus'].strip(),'```'])
 if f.endswith('.gpu'):
  log=z.read(f[:-4]+'.log').decode().splitlines();lines.extend([f"**{f} {log[1]} {log[6]}**",'```',z.read(f).decode().strip(),'```'])
with (P/'实验明细.md').open('x',encoding='utf8') as f:f.write('\n'.join(lines)+'\n')
print('eligible',sum(r['eligible'] for r in rows),'frames',sum(r['L'] for r in rows if r['eligible']),'starts',sum(r['starts'] for r in rows if r['eligible']))
