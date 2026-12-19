"""只核对历史已知前缀；不创建分支或调用专家。"""
from pathlib import Path
from importlib.metadata import version
import sys, json, time
from a3_teacher.archive import Archive
from a3_teacher.longform import replay_to
seed = int(sys.argv[1])
name, stop = {22001: ('baseline_parent_2x5_basic_fixed1000_seed22001',3000),22003:('dev_parent_2x5_basic_seed22003',2200)}[seed]
a = Archive(Path('/data/PROJECT/runs/agent_loop/exams')/name/f'seed_{seed}/diagnostic/seed_{seed}')
assert a.seed == seed
print(json.dumps(dict(case=a.case, after_fields=sorted(next(a.iter_rows())['after']), mujoco=version('mujoco'),lerobot=version('lerobot'))),flush=True)
start=time.monotonic()
c, metrics = replay_to(a,stop,check_every=1)
try:
    checked=metrics.pop('checked_steps')
    assert checked==list(range(stop))
    after=a.row(stop-1)['after']
    keys=('cookies_in_target','cookies_in_source','target_column_counts','target_slot_occupancy','cookies_in_target_mask','success','safety_reason')
    print(json.dumps(dict(metrics=metrics,checked_count=len(checked),seconds=time.monotonic()-start,trace={k:after[k] for k in keys if k in after},physical_ids=[i for i in range(len(c.env._cookie_bodies)) if c.env.privileged_cookie_in_target(i)],render=False,branch=False)))
finally:
    c.close()
