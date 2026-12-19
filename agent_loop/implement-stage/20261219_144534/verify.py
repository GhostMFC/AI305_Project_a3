"""独立核对本轮 CPU 实读回执和旧计划，转存文本，禁止覆盖。"""
from pathlib import Path
import json
import sys
root=Path(__file__).resolve().parent
old=root.parent/'20261219_000305/all-mixed'
def write(name,obj):
    with (root/name).open('x',encoding='utf8') as f: json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False)
for seed,stop in [(22001,3000),(22003,2200)]:
    if str(seed) not in sys.argv: continue
    identity,check=[json.loads(line) for line in (root/f'{seed}.log').read_text(encoding='utf-16').splitlines()]
    assert identity['case']['seed']==seed and check['metrics']['target_step']==stop==check['checked_count']
    assert check['render']==check['branch']==False
    check['delivered_ids']=check.pop('physical_ids')  # 合格 ID 不等于几何区域 ID
    write(f'{seed}.json',{**identity,**check})
if 'cpu' not in sys.argv: sys.exit()
plan=json.loads((old/'plan.json').read_text(encoding='utf8'))
report=json.loads((old/'report.json').read_text(encoding='utf8'))
first,*batches,last=[json.loads(line) for line in (root/'cpu.jsonl').read_text(encoding='utf8').splitlines()]
assert [b['indices'] for b in batches]==plan['batches'] and len(batches)==40
assert all(b['batch']==i and b['device']=='cpu' and b['raw_verified'] and not b['padding'] and b['shapes']==batches[0]['shapes'] for i,b in enumerate(batches))
indices=[j for b in batches for j in b['indices']]
assert len(set(indices))==len(indices)==last['samples']==640
assert last['by_branch']==report['branch_counts'] and sum(i>=plan['new_start'] for i in indices)==last['corrections']==107
write('verified.json',dict(**first,**last,actual_batches=len(batches),shapes=batches[0]['shapes'],repeat=0,padding=False,all_indices_equal_to_local_plan=True))
