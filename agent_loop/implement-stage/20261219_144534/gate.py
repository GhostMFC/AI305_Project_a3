"""从本地轻量快照送入临时进程，在服务器只重放历史前缀。"""
import sys, json, types, time
from pathlib import Path
if len(sys.argv)==1:
    # 保存本轮实际测试的两份源码，避免与协作中的其他版本混淆。
    src=Path('a3_teacher_loop/a3_teacher')
    code={name:(src/(name+'.py')).read_text(encoding='utf8') for name in ('archive_gate','longform')}
    with Path(__file__).with_name('snapshot.py').open('x',encoding='utf8') as f:
        f.write('code='+repr(code)+'\n'+Path(__file__).read_text(encoding='utf8'))
    sys.exit()
import a3_teacher
from a3_teacher.archive import Archive, ArchiveError
for key, text in code.items():
    name='a3_teacher.'+key
    mod=sys.modules[name]=types.ModuleType(name)
    mod.__package__='a3_teacher'
    exec(compile(text,key+'.py','exec'),mod.__dict__)
from a3_teacher.longform import archive_preflight
step=int(sys.argv[1]); assert step in (2801,4204,2200)
seed=22003 if step==2200 else 22001
name='dev_parent_2x5_basic_seed22003' if seed==22003 else 'baseline_parent_2x5_basic_fixed1000_seed22001'
a=Archive(Path('/data/PROJECT/runs/agent_loop/exams')/name/f'seed_{seed}/diagnostic/seed_{seed}')
assert a.seed==seed
start=time.monotonic()
try:
    result=archive_preflight(a,step)
except ArchiveError as exc:
    result=dict(ok=False,reason=str(exc),takeover=False,export=False)
print(json.dumps(dict(archive=str(a.directory),step=step,seconds=time.monotonic()-start,result=result),ensure_ascii=False))
