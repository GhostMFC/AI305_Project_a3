# 只读巡检：合并进程身份、预算、训练异常和最新指标。
import runpy,re,json
from pathlib import Path
c=Path('/home/USER/TEAM/projects/AgentProject/a3_teacher_loop/independent/20261219_004333')
r=runpy.run_path(str(c/'status419.py'))['R']
s=(r/'training.log').read_text(errors='replace').splitlines()
print([x.split('loss:')[-1][:65] for x in s if 'loss:' in x][-2:],sum(bool(re.search(r'(loss|grdn):\s*(nan|inf)|Traceback',x,re.I)) for x in s))
for f in ('training_verified','evaluation_complete','verification'):
 p=r/(f+'.json')
 if p.exists():print(f,json.loads(p.read_text()).get('status'))
