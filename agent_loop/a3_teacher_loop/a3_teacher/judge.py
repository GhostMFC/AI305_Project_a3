"""考试之后的判定：PDF 附加检查与父子配对比较。

附加检查只读诊断记录，和官方 success 并排报告，不改写官方成绩。
配对判定先去掉任何一方无效的种子，再按四格计数给出接受、拒绝或证据不足。
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


def _tilt_degrees(quaternion):
    """MuJoCo 四元数是 (w, x, y, z)；倾角 = 2 * acos(|w|)。"""
    if not quaternion or len(quaternion) != 4:
        return None
    w = max(-1.0, min(1.0, abs(float(quaternion[0]))))
    return math.degrees(2.0 * math.acos(w))


def _columns(positions, tolerance=0.004):
    """按开局 x 坐标把源盒饼干分成四列，返回每个饼干的列号。"""
    xs = sorted({round(float(p[0]), 4) for p in positions})
    # 合并 4 mm 内的相邻值，避免噪声把一列拆成两列。
    merged = []
    for x in xs:
        if not merged or x - merged[-1] > tolerance:
            merged.append(x)
    return [min(range(len(merged)), key=lambda i: abs(merged[i] - float(p[0])))
            for p in positions]


def load_trace(trace_path):
    rows = []
    with Path(trace_path).open(encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        raise ValueError(f'诊断记录为空: {trace_path}')
    return rows


def prefilled_check(rows):
    """开局在目标盒里的饼干，终局是否仍在目标盒内。"""
    first_after = rows[0]['after']
    last_after = rows[-1]['after']
    mask0 = first_after.get('cookies_in_target_mask')
    mask1 = last_after.get('cookies_in_target_mask')
    if not mask0 or not mask1:
        return {'check': 'prefilled_preserved', 'status': 'uncovered',
                'reason': '诊断记录缺少在盒掩码'}
    prefilled = [index for index, inside in enumerate(mask0) if inside]
    if not prefilled:
        return {'check': 'prefilled_preserved', 'status': 'not_applicable',
                'reason': '开局目标盒为空'}
    missing = [index for index in prefilled if not mask1[index]]
    return {'check': 'prefilled_preserved',
            'status': 'passed' if not missing else 'failed',
            'prefilled_ids': prefilled, 'missing_ids': missing}


def lean_check(rows):
    """whole-row-lean：被计入的饼干开局是否都来自指定倾斜列。"""
    first = rows[0]['after']
    last = rows[-1]['after']
    positions = first.get('cookie_positions')
    quaternions = first.get('cookie_quaternions')
    mask1 = last.get('cookies_in_target_mask')
    if not positions or not quaternions or not mask1:
        return {'check': 'lean_column', 'status': 'uncovered',
                'reason': '诊断记录缺少位置、四元数或在盒掩码'}
    tilts = [_tilt_degrees(q) for q in quaternions]
    columns = _columns(positions)
    # 倾斜列：多数饼干的倾角落在 5–15 度，且至少 3 块同列。
    by_column: dict[int, list[float]] = {}
    for column, tilt in zip(columns, tilts):
        if tilt is not None:
            by_column.setdefault(column, []).append(tilt)
    lean_column, best = None, 0
    for column, values in by_column.items():
        hits = sum(5.0 <= value <= 15.0 for value in values)
        if hits >= 3 and hits > best:
            lean_column, best = column, hits
    if lean_column is None:
        return {'check': 'lean_column', 'status': 'not_applicable',
                'reason': '没有识别出约 10 度的倾斜列'}
    counted = [index for index, inside in enumerate(mask1) if inside]
    outside = [index for index in counted if columns[index] != lean_column]
    return {'check': 'lean_column',
            'status': 'passed' if not outside else 'failed',
            'lean_column': lean_column, 'counted': counted,
            'outside_column_ids': outside}


def plan_check(rows):
    """2×10：每次抓取离开源盒的块数，与环境计划对照（诊断列）。"""
    counts = [row['after'].get('cookies_in_source') for row in rows]
    counts = [value for value in counts if value is not None]
    drops, rises = [], []
    for previous, current in zip(counts, counts[1:]):
        delta = previous - current
        if delta > 0:
            drops.append(delta)
        elif delta < 0:
            rises.append(-delta)
    if len(drops) != 4:
        return {'check': 'grasp_plan', 'status': 'unknown',
                'drops': drops, 'rises': rises,
                'reason': f'抓取次数为 {len(drops)}，不是 4 次'}
    first = drops[0]
    expected = [first, 10 - first, first, 10 - first]
    passed = drops == expected and sum(drops) == 20
    return {'check': 'grasp_plan', 'status': 'passed' if passed else 'failed',
            'drops': drops, 'rises': rises, 'expected_from_first': expected}


def extra_checks(task, trace_path):
    """按任务返回附加检查清单；rotated-target 的沿槽位放置没有代码检查。"""
    task = str(task)
    if task == 'rotated-target':
        return [{'check': 'slot_aligned_placement', 'status': 'uncovered',
                 'reason': '课程代码未检查沿槽位放置'}]
    rows = load_trace(trace_path)
    checks = []
    if task in ('prefilled', 'variable-prefill'):
        checks.append(prefilled_check(rows))
    if task in ('whole-row-lean', '2x10-whole-row-lean'):
        checks.append(lean_check(rows))
    if task == '2x10' or task.startswith('2x10-'):
        checks.append(plan_check(rows))
    return checks


def _valid(row):
    return bool(row.get('valid'))


def _task_key(row):
    return row.get('task_key') or f'{row.get("task")}/{row.get("profile")}'


def _valid_runs(rows):
    """按 (种子, 重复序号) 保留最后一次有效记录；旧记录按第 1 次处理。"""
    runs = {}
    for row in rows:
        if not _valid(row):
            continue
        runs[(int(row['seed']), int(row.get('repeat', 1)))] = row
    return runs


def _seed_aggregate(run_map):
    """把同一环境种子的多次重复合成一个 seed 级估计。"""
    by_seed = {}
    for (seed, repeat), row in run_map.items():
        bucket = by_seed.setdefault(seed, {
            'runs': 0, 'successes': 0, 'cookies': 0.0, 'steps': 0.0,
            'task_key': _task_key(row), 'rows': {},
        })
        bucket['runs'] += 1
        bucket['successes'] += int(bool(row.get('success')) and not row.get('safety_termination', False))
        bucket['cookies'] += float(row.get('cookies_in_target') or 0)
        bucket['steps'] += float(row.get('steps') or 0)
        bucket['rows'][repeat] = row
    for bucket in by_seed.values():
        bucket['success_rate'] = bucket['successes'] / bucket['runs']
        bucket['mean_cookies'] = bucket['cookies'] / bucket['runs']
        bucket['mean_steps'] = bucket['steps'] / bucket['runs']
    return by_seed


def _invalid_seeds(rows):
    seen, valid = set(), set()
    for row in rows:
        seed = int(row['seed'])
        seen.add(seed)
        if _valid(row):
            valid.add(seed)
    return sorted(seen - valid)


def paired_judgement(parent_rows, child_rows, criteria):
    """按种子配对比较父模型和候选；重复运行先合成 seed 级成功率。"""
    parent = _seed_aggregate(_valid_runs(parent_rows))
    child = _seed_aggregate(_valid_runs(child_rows))
    common = sorted(set(parent) & set(child))
    cells = {'both_success': 0, 'parent_only': 0, 'child_only': 0, 'both_fail': 0}
    per_task = {}
    task_mismatch = []
    for seed in common:
        p, c = parent[seed], child[seed]
        key = p['task_key']
        if c['task_key'] != key:
            task_mismatch.append(seed)
            continue
        bucket = per_task.setdefault(key, {'pairs': 0, 'parent_success': 0.0,
                                           'child_success': 0.0, 'net_gain': 0.0})
        bucket['pairs'] += 1
        bucket['parent_success'] += p['success_rate']
        bucket['child_success'] += c['success_rate']
        bucket['net_gain'] += c['success_rate'] - p['success_rate']
        # 四格保留逐次运行的对照，作为诊断列；判定用 seed 级成功率。
        for repeat in sorted(set(p['rows']) & set(c['rows'])):
            pr, cr = p['rows'][repeat], c['rows'][repeat]
            if pr.get('success') and cr.get('success'):
                cells['both_success'] += 1
            elif pr.get('success'):
                cells['parent_only'] += 1
            elif cr.get('success'):
                cells['child_only'] += 1
            else:
                cells['both_fail'] += 1

    min_pairs = int(criteria.get('min_pairs', 10))
    min_gain = float(criteria.get('min_net_gain', 2))
    target_tasks = criteria.get('target_tasks') or sorted(per_task)
    target_pairs = sum(per_task.get(task, {}).get('pairs', 0) for task in target_tasks)
    net_gain = sum(per_task.get(task, {}).get('net_gain', 0.0)
                   for task in target_tasks)

    reasons = []
    insufficient = False
    if target_pairs < min_pairs:
        reasons.append(f'目标集有效配对 {target_pairs} < {min_pairs}')
        insufficient = True
    if task_mismatch:
        reasons.append(f'任务/档位不一致的种子: {task_mismatch}')
        insufficient = True
    for family in criteria.get('regression_families', []):
        pairs = sum(per_task.get(task, {}).get('pairs', 0) for task in family['tasks'])
        required = int(family.get('min_pairs', 5))
        if pairs < required:
            reasons.append(f'回归族 {family["name"]} 配对 {pairs} < {required}')
            insufficient = True
            continue
        parent_success = sum(per_task.get(task, {}).get('parent_success', 0.0)
                             for task in family['tasks'])
        child_success = sum(per_task.get(task, {}).get('child_success', 0.0)
                            for task in family['tasks'])
        if child_success + 1e-9 < parent_success:
            reasons.append(f'回归族 {family["name"]} 成功率下降 '
                           f'{parent_success:.2f} → {child_success:.2f}')

    if insufficient:
        decision = 'insufficient'
    elif reasons:
        decision = 'reject'
    elif net_gain + 1e-9 >= min_gain:
        decision = 'accept'
    else:
        decision = 'reject'
    return {
        'decision': decision,
        'reasons': reasons,
        'common_seeds': common,
        'cells': cells,
        'net_gain': net_gain,
        'target_pairs': target_pairs,
        'per_task': per_task,
        'task_mismatch': task_mismatch,
        'invalid_parent': _invalid_seeds(parent_rows),
        'invalid_child': _invalid_seeds(child_rows),
    }


def episode_metrics(task, episode, safety_termination=False):
    """官方得分可能只计新增；满分按场景盒内配额单独核对。"""
    episode = episode or {}
    scenario = episode.get('scenario_metrics') or {}
    target = 20 if task.startswith('2x10') else 10
    counts = scenario.get('target_counts')
    quotas = (episode.get('randomization') or {}).get('target_quotas')
    if task == 'two-boxes':
        quotas = quotas or [5, 5]
    elif quotas is None:
        quotas = [target]
    if (not isinstance(quotas, list) or not quotas
            or any(type(n) is not int or n <= 0 for n in quotas)):
        raise ValueError('场景目标配额格式无效')
    if counts is None and task not in ('prefilled', 'variable-prefill', 'two-boxes'):
        counts = [episode.get('cookies_in_target')]
    checked = (isinstance(counts, list) and isinstance(quotas, list)
               and len(counts) == len(quotas) and bool(counts)
               and all(type(n) is int and n >= 0 for n in counts)
               and all(type(n) is int and n > 0 for n in quotas))
    return {'official_success': bool(episode.get('success')),
            'success': bool(episode.get('success')) and not safety_termination,
            'official_score': episode.get('score', episode.get('cookies_in_target')),
            'official_max_score': episode.get('max_score'),
            'target_counts': counts, 'target_quotas': quotas,
            'target_count': sum(quotas),
            'final_in_box': sum(counts) if checked else None,
            'quota_checked': checked,
            'perfect': checked and counts == quotas and not safety_termination}


def summarize_rows(rows):
    valid = [row for row in rows if _valid(row)]
    successes = [row for row in valid if row.get('success') and not row.get('safety_termination')]
    steps = [int(row['steps']) for row in valid if row.get('steps') is not None]
    cookies = [int(row.get('cookies_in_target', 0)) for row in valid]
    per_seed = _seed_aggregate(_valid_runs(rows))
    per_seed_out = {
        str(seed): {key: value for key, value in bucket.items() if key != 'rows'}
        for seed, bucket in sorted(per_seed.items())
    }
    groups = {}
    for row in rows:
        key = _task_key(row)
        bucket = groups.setdefault(key, {'records': 0, 'valid': 0, 'invalid': 0,
                                         'perfect': 0, 'successes': 0, 'safety_terminations': 0})
        bucket['records'] += 1
        if _valid(row):
            bucket['valid'] += 1
            bucket['perfect'] += int(bool(row.get('perfect', False)) and not row.get('safety_termination', False))
            bucket['successes'] += int(bool(row.get('success')) and not row.get('safety_termination', False))
            bucket['safety_terminations'] += int(bool(row.get('safety_termination')))
        else:
            bucket['invalid'] += 1
    for bucket in groups.values():
        bucket['perfect_rate'] = bucket['perfect'] / bucket['valid'] if bucket['valid'] else None
        bucket['success_rate'] = bucket['successes'] / bucket['valid'] if bucket['valid'] else None
    return {
        'records': len(rows), 'valid': len(valid), 'invalid': len(rows) - len(valid),
        'successes': len(successes), 'success_rate': (len(successes) / len(valid)
                                                      if valid else None),
        'mean_cookies': (sum(cookies) / len(cookies) if cookies else None),
        'mean_steps': (sum(steps) / len(steps) if steps else None),
        'seeds': len(per_seed), 'per_seed': per_seed_out, 'groups': groups,
    }


def _load_rows(path):
    path = Path(path)
    if path.suffix == '.json':
        value = json.loads(path.read_text(encoding='utf-8'))
        return value['rows'] if isinstance(value, dict) and 'rows' in value else value
    rows = []
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description='附加检查与父子配对判定')
    sub = parser.add_subparsers(dest='action', required=True)
    extra = sub.add_parser('extra')
    extra.add_argument('--task', required=True)
    extra.add_argument('--trace', type=Path, required=True)
    pair = sub.add_parser('pair')
    pair.add_argument('--parent', type=Path, required=True,
                      help='父模型 per_seed.jsonl 或 summary.json')
    pair.add_argument('--child', type=Path, required=True,
                      help='候选 per_seed.jsonl 或 summary.json')
    pair.add_argument('--criteria', type=Path)
    pair.add_argument('--contract', type=Path,
                      help='从合同读取判定门槛，优先于 --criteria')
    pair.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    if args.action == 'extra':
        print(json.dumps(extra_checks(args.task, args.trace), indent=2, ensure_ascii=False))
        return
    if args.contract:
        from .contract import load_contract
        criteria = load_contract(args.contract, verify_model=False)['criteria']
    elif args.criteria:
        criteria = json.loads(args.criteria.read_text(encoding='utf-8'))
    else:
        criteria = {'min_pairs': 10, 'min_net_gain': 2,
                    'regression_families': [
                        {'name': '2x5/basic', 'tasks': ['2x5/basic'],
                         'min_pairs': 5}]}
    result = paired_judgement(_load_rows(args.parent), _load_rows(args.child), criteria)
    if args.output:
        args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n',
                               encoding='utf-8')
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
