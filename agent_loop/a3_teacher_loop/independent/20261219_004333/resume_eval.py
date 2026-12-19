from supervisor355 import *
from eval_common import verify_row,lines,eval_seconds
import shutil
lock=(R/'supervisor.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
assert load('training_verified.json')['status']=='verified' and load('testing_exit.json')['exit_code']==1
assert load('completion_notice.json')['exit_code']==load('testing_resume_exit.json')['exit_code']==1
assert len(load('fresh_reset.json')['scenes'])==60
for path in R.glob('*_identity.json'):
 d=load(path.name)
 if 'pid' not in d:continue
 try: assert identity(d['pid'])['start_ticks']!=d['start_ticks'] or boot!=d['boot']
 except FileNotFoundError:pass
models,expected,plan=context(R)
for row in lines(R/'screen_parent.jsonl'):
 if row['valid']:verify_row(row,models['parent'])
 else:assert row['reason']=='evaluation_interrupted' and not Path(row['report']).exists()
assert eval_seconds(R)<load('budget.json')['remaining']
# 保存原始退出回执，评测按同一账本续跑，不重复已有效的结果。
archive=R/'interruption_060738';archive.mkdir()
for name in ['evaluation_exit.json','evaluation_process.json','unfinished.json',*[f'offline_{k}_complete.json' for k in models]]:shutil.copy2(R/name,archive/name)
record('fresh_identity.json',**identity(os.getpid()),reason='fresh env per seed; exact reset metadata')
code=1
try:
 stage('testing_fresh','evaluate.py',extra={'REMAINING_SECONDS':str(load('budget.json')['remaining'])})
 stage('reports','verify_results.py');assert load('verification.json')['status']=='verified';code=0
finally:record('fresh_notice.json',exit_code=code)
