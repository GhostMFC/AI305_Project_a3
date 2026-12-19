"""正式面板从逐回合报告重算；历史合同不补写、不推测缺失字段。"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from decimal import Decimal
import json
import math
from pathlib import Path

from .ledger import read_ledger
from .phase_config_20261215_2327 import phase_weights
from .contract import load_contract, final_exam_schedule


class DecisionError(ValueError):
    """正式决策证据不完整或不允许。"""


ALLOWED_ACTIONS = ('continue', 'stop', 'rollback', 'request_sol', 'advance', 'stop_training')


@dataclass(frozen=True)
class Decision:
    decision_id: str
    action: str
    node_id: str
    contract_id: str
    status_seq: int
    evidence: dict
    contract_check: bool = True

    def as_dict(self):
        return self.__dict__.copy()


def _num(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise DecisionError(f'{name} 必须是有限数字')
    return float(value)


def _path(root, value):
    if not isinstance(value, str) or not value:
        raise DecisionError('缺少产物路径')
    path = Path(value)
    return (path if path.is_absolute() else root / path).resolve()


def _panel_contract(root, rows, node_id, panel_name='formal'):
    nodes = [r for r in rows if r.get('event') == 'node_created' and r.get('node_id') == node_id]
    if len(nodes) != 1:
        raise DecisionError('节点没有唯一冻结合同')
    node = nodes[0]
    contract = load_contract(_path(root, node.get('contract')))
    if contract.get('engineering_scope') is not None:
        raise DecisionError('工程冒烟不得进入正式课程决策')
    if any(contract.get(k) != node.get(k) for k in ('node_id', 'contract_id', 'stage')):
        raise DecisionError('节点与冻结合同不一致')
    spec = contract.get(f'{panel_name}_panel')
    if not isinstance(spec, dict) or spec.get('schema_version') != 1:
        raise DecisionError('合同缺少 formal_panel schema_version=1')
    groups = spec.get('groups')
    if not isinstance(groups, dict) or not groups:
        raise DecisionError('合同未冻结 formal_panel.groups')
    for key in ('reserved_next_segment', 'reserved_evaluation'):
        if _num(spec.get(key), key) < 0:
            raise DecisionError('合同预留预算不得为负')
    legal = {(x['task'], x['profile']) for x in final_exam_schedule()}
    seen = set()
    for name, group in groups.items():
        if not isinstance(group, dict):
            raise DecisionError(f'冻结分组无效: {name}')
        tasks, seeds = group.get('tasks'), group.get('seeds')
        if (not isinstance(tasks, list) or not tasks or any(not isinstance(t, str) for t in tasks)
                or len(set(tasks)) != len(tasks) or not isinstance(seeds, list) or not seeds
                or any(type(s) is not int or not
                       ((22100 <= s <= 22139) if panel_name == 'confirmation' else
                        (22000 <= s <= 22019)) for s in seeds)
                or len(set(seeds)) != len(seeds) or group.get('repeats') != 2
                or group.get('kind') not in ('new', 'old')):
            raise DecisionError(f'冻结分组 tasks/seeds/repeats/kind 无效: {name}')
        for task in tasks:
            identity = (task, group.get('profile'), group['kind'])
            if identity[:2] not in legal or identity in seen:
                raise DecisionError(f'冻结分组任务重复或非法: {name}')
            seen.add(identity)
    if panel_name == 'confirmation':
        seed_sets = {tuple(g['seeds']) for g in groups.values()}
        if len(seed_sets) != 1 or any(len(g['seeds']) != 5 for g in groups.values()):
            raise DecisionError('确认面板每组须冻结相同五个确认种子')
        formal = contract.get('formal_panel', {}).get('groups', {})
        coverage = {(t, g['profile'], g['kind']) for g in formal.values() for t in g['tasks']}
        if not coverage <= seen:
            raise DecisionError('确认面板不得遗漏开发面板的新旧任务')
    stage = contract['stage']
    new = {(t, p) for t, p, k in seen if k == 'new'}
    required = ({(t, 'basic') for t in ('2x5', '2x10')} if stage in ('S1-A', 'S1-B') else
                {(t, p) for t in ('2x5', '2x10') for p in ('medium', 'advanced')} if stage == 'S2' else
                {(t, p) for t, p in legal if t not in ('2x5', '2x10')} if stage == 'S3' else new)
    if (stage not in ('S1-A', 'S1-B', 'S2', 'S3', 'S4') or not new or new != required
            or (stage != 'S1-A' and not any(k == 'old' for _, _, k in seen))):
        raise DecisionError('冻结面板缺少阶段必要新组或旧组')
    return node, contract, spec


def _round_groups(root, rows, node_id, contract, spec, evaluation, panel_name='formal'):
    """exam_ids 按组索引，每个 task 一个考试；只读取该轮该检查点。"""
    from .exam import _classify
    from .judge import episode_metrics
    from .failure_classification import classify_failure
    checkpoint = _path(root, evaluation.get('checkpoint'))
    if (evaluation.get('valid') is not True or evaluation.get('panel') != panel_name
            or evaluation.get('node_id') != node_id
            or evaluation.get('contract_id') != contract['contract_id']
            or type(evaluation.get('round_id')) is not int or evaluation['round_id'] < 1
            or not checkpoint.exists()):
        raise DecisionError('正式评测索引或检查点无效')
    indices = evaluation.get('exam_ids')
    if not isinstance(indices, dict) or set(indices) != set(spec['groups']):
        raise DecisionError('评测索引必须覆盖全部冻结组')
    groups, used_exams, used_reports = {}, set(), set()
    for name, frozen in spec['groups'].items():
        ids = indices[name]
        if not isinstance(ids, list) or len(ids) != len(frozen['tasks']) or any(not isinstance(x, str) for x in ids):
            raise DecisionError(f'分组考试索引不完整: {name}')
        results, tasks = [], set()
        for exam_id in ids:
            exams = [r for r in rows if r.get('event') == 'exam_started' and r.get('exam_id') == exam_id]
            if len(exams) != 1 or exam_id in used_exams:
                raise DecisionError('考试索引不唯一')
            used_exams.add(exam_id)
            exam = exams[0]
            task = exam.get('task')
            max_steps = 12000 if str(task).startswith('2x10') else 6000
            if (exam.get('node_id') != node_id or exam.get('contract') != contract['contract_id']
                    or task not in frozen['tasks'] or task in tasks
                    or exam.get('profile') != frozen['profile'] or exam.get('seeds') != frozen['seeds']
                    or exam.get('repeats') != 2 or exam.get('max_steps') != max_steps
                    or exam.get('diagnostic_mode') != 'off' or exam.get('panel', 'formal') != panel_name
                    or _path(root, exam.get('checkpoint') or exam.get('model')) != checkpoint
                    or exam.get('seq', 0) >= evaluation['seq']):
                raise DecisionError(f'考试与冻结面板或检查点不一致: {exam_id}')
            tasks.add(task)
            runs = [r for r in rows if r.get('event') == 'seed_completed' and r.get('exam_id') == exam_id]
            attempts, valid = set(), {}
            for run in runs:
                key = (run.get('seed'), run.get('repeat'))
                attempt = run.get('attempt')
                if (key[0] not in frozen['seeds'] or key[1] not in (1, 2)
                        or type(attempt) is not int or attempt < 1 or (*key, attempt) in attempts
                        or run.get('node_id') != node_id
                        or not exam['seq'] < run.get('seq', 0) < evaluation['seq']
                        or type(run.get('valid')) is not bool):
                    raise DecisionError('回合身份、尝试或事件顺序无效')
                attempts.add((*key, attempt))
                if not run['valid']:
                    continue
                if key in valid:
                    raise DecisionError('同一 seed/repeat 存在多个有效 attempt')
                if (run.get('task') != task or run.get('profile') != frozen['profile']
                        or run.get('max_steps') != max_steps
                        or _path(root, run.get('checkpoint')) != checkpoint
                        or not isinstance(run.get('report'), str)):
                    raise DecisionError('有效回合缺少任务、检查点或报告绑定')
                report = _path(root, run['report'])
                if report in used_reports:
                    raise DecisionError('不同回合不能复用报告')
                used_reports.add(report)
                ok, episode, reason, safety = _classify(0, report, key[0], '', max_steps)
                if not ok:
                    raise DecisionError(f'正式回合报告无效: {reason}')
                try:
                    metrics = episode_metrics(task, episode, safety)
                except (ValueError, TypeError) as error:
                    raise DecisionError('正式回合配额格式无效') from error
                if not metrics['quota_checked']:
                    raise DecisionError('正式回合缺少实际配额计数')
                valid[key] = dict(task=task, profile=frozen['profile'], seed=key[0], repeat=key[1],
                                  attempt=attempt, seq=run['seq'], checkpoint=str(checkpoint),
                                  failure_classifications=classify_failure(task, episode, safety),
                                  valid=True, safety_termination=safety, **metrics)
            if set(valid) != {(s, r) for s in frozen['seeds'] for r in (1, 2)}:
                raise DecisionError(f'正式分组缺少有效 seed/repeat: {name}')
            results.extend(valid.values())
        rate = sum(x['perfect'] for x in results) / len(results)
        groups[name] = dict(frozen, results=results, perfect_rate=rate,
                            safety_terminations=sum(x['safety_termination'] for x in results))
        if frozen['kind'] == 'new':
            groups[name]['new_group_rate'] = rate
    return groups


def recovery_evidence(root, *, action, node_id):
    """只从冻结合同、真实账本和逐回合报告生成恢复依据。"""
    root = Path(root).resolve()
    rows, state = read_ledger(root)
    if state.get('tail_partial'):
        raise DecisionError('恢复前必须对账未提交尾行')
    _, contract, _ = _panel_contract(root, rows, node_id)
    panel = build_panel(root, node_id=node_id)
    if action == 'rollback':
        before, after = ((.8, .9) if contract['stage'] == 'S4' else (.5, .65))
        if (contract['stage'] == 'S1-A' or contract['training']['replay_ratio'] != before
                or max(panel['old_group_drops'].values(), default=0) <= .10):
            raise DecisionError('回滚要求真实旧组下降严格超过10个百分点及尚未提高的回放比例')
        # 初始检查点是已由旧组基线重算核验的父最佳检查点。
        baseline_root, baseline_contract = _baseline_parent(root, contract)
        return dict(action=action, evaluation_seq=panel['evaluation_seq'],
                    from_checkpoint=panel['latest_checkpoint'],
                    to_checkpoint=str(_path(baseline_root, baseline_contract['training']['initial_checkpoint'])),
                    replay_ratio=after, previous_replay_ratio=before,
                    old_group_drops=panel['old_group_drops'])
    if action != 'confirmation_callback':
        raise DecisionError('不支持的恢复动作')
    _, _, spec = _panel_contract(root, rows, node_id, 'confirmation')
    relevant = [r for r in rows if r.get('node_id') == node_id]
    stops = [r for r in relevant if r['event'] == 'node_stopped']
    starts = [r for r in relevant if r['event'] == 'node_started']
    if (not stops or not starts or stops[-1]['attempt'] != starts[-1]['attempt']
            or _path(root, stops[-1].get('best_checkpoint')) != Path(panel['latest_checkpoint'])):
        raise DecisionError('确认必须绑定已停止节点的当前选定检查点')
    confirmations = [r for r in relevant if r['event'] == 'node_evaluated'
                     and r.get('panel') == 'confirmation']
    if len(confirmations) != 1 or confirmations[0]['seq'] <= stops[-1]['seq']:
        raise DecisionError('每个节点必须恰有一次停止后的确认评测')
    evaluation = confirmations[0]
    if _path(root, evaluation.get('checkpoint')) != Path(panel['latest_checkpoint']):
        raise DecisionError('确认检查点与已冻结选点不一致')
    groups = _round_groups(root, rows, node_id, contract, spec, evaluation, 'confirmation')
    drops = {}
    for name, group in groups.items():
        if group['kind'] != 'old':
            continue
        baseline_root, baseline_contract = _baseline_parent(root, contract)
        parent_root = _path(baseline_root, baseline_contract.get('parent_experiment'))
        parent_rows, parent_state = read_ledger(parent_root)
        if parent_state.get('tail_partial'):
            raise DecisionError('确认旧组基线账本不完整')
        parent_id = baseline_contract.get('parent_node_id')
        _, parent_contract, parent_spec = _panel_contract(parent_root, parent_rows, parent_id, 'confirmation')
        binding = group.get('baseline', {})
        baseline_rows = [r for r in parent_rows if r.get('seq') == binding.get('evaluation_seq')
                         and r.get('event') == 'node_evaluated' and r.get('node_id') == parent_id]
        if (len(baseline_rows) != 1 or _path(parent_root, baseline_rows[0].get('checkpoint'))
                != _path(baseline_root, baseline_contract['training']['initial_checkpoint'])):
            raise DecisionError('确认旧组基线未绑定父检查点')
        baseline = _round_groups(parent_root, parent_rows, parent_id, parent_contract,
                                 parent_spec, baseline_rows[0], 'confirmation').get(binding.get('group'))
        if not baseline or any(baseline[k] != group[k] for k in ('tasks', 'profile', 'seeds', 'repeats')):
            raise DecisionError('确认旧组基线口径不一致')
        drops[name] = float(Decimal(str(baseline['perfect_rate'])) - Decimal(str(group['perfect_rate'])))
    failed = (any(g['perfect_rate'] < .75 for g in groups.values() if g['kind'] == 'new')
              if contract['stage'] != 'S1-A' else False)
    failed = failed or max(drops.values(), default=0) > .10
    failed = failed or (contract['stage'] in ('S1-A', 'S1-B')
                        and any(g['safety_terminations'] for g in groups.values()))
    if not failed:
        raise DecisionError('实际确认通过，不允许失败回调')
    return dict(action=action, evaluation_seq=evaluation['seq'],
                to_checkpoint=panel['latest_checkpoint'], confirmation_failed=True,
                review_required=bool(contract.get('callback_of')), old_group_drops=drops)


def _baseline_parent(root, contract):
    """同阶段恢复沿用原冻结基线，不把最近失败节点变成新基线。"""
    visited = set()
    while contract.get('rollback_of') or contract.get('callback_of'):
        if root in visited:
            raise DecisionError('恢复父链存在循环')
        visited.add(root)
        root = _path(root, contract.get('parent_experiment'))
        rows, state = read_ledger(root)
        if state.get('tail_partial'):
            raise DecisionError('恢复父链账本不完整')
        _, parent, _ = _panel_contract(root, rows, contract.get('parent_node_id'))
        if parent['stage'] != contract['stage']:
            raise DecisionError('恢复父链阶段不一致')
        contract = parent
    return root, contract


def build_panel(root, *, node_id):
    """schema 1 冻结分组；round_id/exam_ids 索引每轮，baseline 索引父评测。"""
    root = Path(root).resolve()
    rows, state = read_ledger(root)
    if state.get('tail_partial'):
        raise DecisionError('账本存在未提交尾行')
    _, contract, spec = _panel_contract(root, rows, node_id)
    from .loop import build_status
    status = build_status(root, contract_id=contract['contract_id'])
    current = next((n for n in status['nodes'] if n['node_id'] == node_id), None)
    if (not current or status.get('node_id') != node_id or current.get('status') in
            ('invalid', 'needs_review', 'running', 'stopped_unknown')):
        raise DecisionError('当前节点状态不允许正式决策')
    jobs = current.get('training_jobs', [])
    if not jobs or jobs[-1].get('status') != 'completed' or jobs[-1].get('review_required'):
        raise DecisionError('最新训练作业未完成或待对账')
    output = _path(root, jobs[-1].get('checkpoint_dir'))
    try:
        receipt = json.loads((output / 'training_receipt.json').read_text(encoding='utf-8'))
        checkpoint = _path(root, receipt['checkpoint'])
        checkpoint.relative_to(output)
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise DecisionError('当前作业缺少绑定实际检查点的训练回执') from error
    evaluations = [r for r in rows if r.get('event') == 'node_evaluated'
                   and r.get('node_id') == node_id and r.get('panel') == 'formal' and r.get('valid') is True]
    if not evaluations:
        raise DecisionError('节点缺少正式有效评测')
    evaluations.sort(key=lambda r: r['seq'])
    round_ids = [r.get('round_id') for r in evaluations]
    if (any(type(r) is not int or r < 1 for r in round_ids)
            or any(a >= b for a, b in zip(round_ids, round_ids[1:]))):
        raise DecisionError('有效评测 round_id 必须唯一递增')
    if _path(root, evaluations[-1].get('checkpoint')) != checkpoint or not checkpoint.exists():
        raise DecisionError('最新正式评测不是当前训练完成检查点')
    history, groups, history_exams = [], None, set()
    for evaluation in evaluations[-4:]:
        groups = _round_groups(root, rows, node_id, contract, spec, evaluation)
        round_exams = {eid for ids in evaluation['exam_ids'].values() for eid in ids}
        if round_exams & history_exams:
            raise DecisionError('不同评测轮次不能复用同一考试')
        history_exams.update(round_exams)
        history.append({'valid': True, 'round_id': evaluation['round_id'], 'seq': evaluation['seq'],
                        'minimum_new_group_rate': min(g['perfect_rate'] for g in groups.values()
                                                      if g['kind'] == 'new')})
    old = {}
    old_groups = {k: g for k, g in spec['groups'].items() if g['kind'] == 'old'}
    if old_groups:
        baseline_root, baseline_contract = _baseline_parent(root, contract)
        parent_root = _path(baseline_root, baseline_contract.get('parent_experiment'))
        parent_id = baseline_contract.get('parent_node_id')
        parent_rows, parent_state = read_ledger(parent_root)
        if parent_state.get('tail_partial') or not parent_id:
            raise DecisionError('旧组缺少完整父节点账本')
        _, parent_contract, parent_spec = _panel_contract(parent_root, parent_rows, parent_id)
        stops = [r for r in parent_rows if r.get('event') == 'node_stopped' and r.get('node_id') == parent_id]
        if not stops or not stops[-1].get('best_checkpoint'):
            raise DecisionError('父节点未冻结最优检查点')
        best = _path(parent_root, stops[-1]['best_checkpoint'])
        if best != _path(baseline_root, baseline_contract.get('training', {}).get('initial_checkpoint')):
            raise DecisionError('旧组基线必须绑定父最佳检查点')
        cache = {}
        for name, group in old_groups.items():
            binding = group.get('baseline')
            if not isinstance(binding, dict):
                raise DecisionError('旧组缺少冻结 baseline 索引')
            seq = binding.get('evaluation_seq')
            matched = [r for r in parent_rows if r.get('event') == 'node_evaluated' and r.get('seq') == seq
                       and r.get('node_id') == parent_id]
            if (len(matched) != 1 or seq >= stops[-1]['seq']
                    or _path(parent_root, matched[0].get('checkpoint')) != best):
                raise DecisionError('旧组 baseline 未指向父最佳检查点评测')
            if seq not in cache:
                cache[seq] = _round_groups(parent_root, parent_rows, parent_id, parent_contract, parent_spec, matched[0])
            baseline = cache[seq].get(binding.get('group'))
            if not baseline or any(baseline[k] != group[k] for k in ('tasks', 'profile', 'seeds', 'repeats')):
                raise DecisionError('旧组与父基线口径不一致')
            old[name] = float(Decimal(str(baseline['perfect_rate'])) - Decimal(str(groups[name]['perfect_rate'])))
    used = current.get('budget_used', {})
    if used.get('uncertain') or used.get('active') or used.get('exam_unresolved'):
        raise DecisionError('预算仍有运行中或未对账区间')
    panel = {'kind': 'formal', 'stage': contract['stage'], 'node_id': node_id,
             'latest_job_id': jobs[-1]['job_id'], 'evaluation_seq': evaluations[-1]['seq'],
             'contract_id': contract['contract_id'], 'groups': groups,
             'latest_checkpoint': str(checkpoint), 'status_latest_checkpoint': str(checkpoint),
             'new_group_history': history, 'old_group_drops': old,
             'safety_terminations': sum(g['safety_terminations'] for g in groups.values()),
             'budget': {'used': _num(used.get('wall_hours'), 'budget.used'),
                        'limit': _num(contract.get('budget', {}).get('wall_hours'), 'budget.limit'),
                        'reserved_next_segment': spec['reserved_next_segment'],
                        'reserved_evaluation': spec['reserved_evaluation']}}
    return validate_panel(panel, stage=contract['stage'], contract_id=contract['contract_id'])


def validate_panel(panel, *, stage, contract_id=None):
    if not isinstance(panel, dict) or panel.get('kind') != 'formal':
        raise DecisionError('短筛、离线或开发/确认结果不能用于正式决策')
    if contract_id is not None and panel.get('contract_id') != contract_id:
        raise DecisionError('面板合同与节点合同不一致')
    if panel.get('stage') != stage:
        raise DecisionError('面板阶段与节点阶段不一致')
    groups = panel.get('groups')
    if not isinstance(groups, dict) or not groups:
        raise DecisionError('正式面板缺少分组')
    for name, group in groups.items():
        if not isinstance(group, dict) or not isinstance(group.get('tasks'), list) or not group['tasks']:
            raise DecisionError(f'面板分组 {name} 缺少 task')
        seeds = group.get('seeds')
        if not isinstance(seeds, list) or not seeds or not all(type(x) is int for x in seeds):
            raise DecisionError(f'面板分组 {name} 缺少固定 seeds')
        if group.get('repeats') != 2:
            raise DecisionError(f'面板分组 {name} 必须重复 2 次')
        results = group.get('results')
        expected = {(t, s, r) for t in group['tasks'] for s in seeds for r in (1, 2)}
        if not isinstance(results, list) or len(results) != len(expected):
            raise DecisionError(f'面板分组 {name} task/seed/repeat 不完整')
        seen = set()
        for result in results:
            if not isinstance(result, dict) or result.get('valid') is not True:
                raise DecisionError(f'面板分组 {name} 存在无效结果')
            identity = (result.get('task'), result.get('seed'), result.get('repeat'))
            if identity not in expected or identity in seen:
                raise DecisionError(f'面板分组 {name} 存在重复或未绑定结果')
            seen.add(identity)
    budget = panel.get('budget')
    if not isinstance(budget, dict) or _num(budget.get('used'), 'budget.used') < 0:
        raise DecisionError('正式面板缺少已用预算')
    if _num(budget.get('limit'), 'budget.limit') <= 0:
        raise DecisionError('正式面板缺少预算上限')
    for key in ('reserved_next_segment', 'reserved_evaluation'):
        if _num(budget.get(key), f'budget.{key}') < 0:
            raise DecisionError(f'必须预留 {key} 预算')
    if not panel.get('latest_checkpoint') or panel.get('latest_checkpoint') != panel.get('status_latest_checkpoint'):
        raise DecisionError('正式面板缺少 status 绑定的最新检查点')
    return panel


def allowed_actions(status, panel, *, stage, status_seq, contract_id):
    if status.get('status_seq') != status_seq:
        raise DecisionError('status seq 已过期，必须重新查询')
    if status.get('contract_id') != contract_id:
        raise DecisionError('status 合同与决策合同不一致')
    validate_panel(panel, stage=stage, contract_id=contract_id)
    from .role_authorization import diagnosis_triggers
    actions = {'stop_training'}
    if diagnosis_triggers(panel):
        actions.add('request_sol')
    plateau = False
    history = [x for x in panel.get('new_group_history', []) if isinstance(x, dict) and x.get('valid') is True]
    if len(history) >= 4:
        rates = [_num(x.get('minimum_new_group_rate'), 'minimum_new_group_rate') for x in history[-4:]]
        if all(Decimal(str(rates[i])) - Decimal(str(rates[i - 1])) < Decimal('.05') for i in range(1, 4)):
            plateau = True
            actions.add('stop')
    old_drop = max((_num(v, 'old_group_drop') for v in panel.get('old_group_drops', {}).values()), default=0)
    if old_drop > .10:
        return tuple(x for x in ALLOWED_ACTIONS if x in {'rollback', 'request_sol', 'stop_training'})
    rates = [_num(g.get('new_group_rate', g.get('perfect_rate')), 'new_group_rate')
             for g in panel['groups'].values() if g.get('kind', 'new') == 'new']
    safety_ok = stage not in ('S1-A', 'S1-B') or panel.get('safety_terminations', 0) == 0
    exhausted = (panel['budget']['used'] + panel['budget']['reserved_next_segment']
                 + panel['budget']['reserved_evaluation'] >= panel['budget']['limit'])
    if exhausted:
        actions.add('stop')
    if (plateau or exhausted) and (stage == 'S1-A' or all(rate >= .75 for rate in rates)) and safety_ok:
        actions.add('advance')
    if not exhausted and not plateau:
        actions.add('continue')
    return tuple(x for x in ALLOWED_ACTIONS if x in actions)


def training_adjustments(values, *, stage=None):
    """只允许配比和完整阶段权重。专家提案可暂不绑定阶段。"""
    if not isinstance(values, dict) or not values or values.keys() - {'phase_weights', 'replay_ratio'}:
        raise DecisionError('只允许指定 replay_ratio 或 phase_weights，至少一项')
    result = {}
    if 'phase_weights' in values:
        if not isinstance(values['phase_weights'], dict):
            raise DecisionError('phase_weights 必须为完整六键对象')
        try:
            result['phase_weights'] = phase_weights(values['phase_weights'])
        except ValueError as exc:
            raise DecisionError(str(exc)) from exc
    if 'replay_ratio' in values:
        allowed = ((0., .5, .65, .8, .9) if stage is None else (0.,) if stage == 'S1-A'
                   else (.8, .9) if stage == 'S4' else (.5, .65))
        ratio = values['replay_ratio']
        if type(ratio) not in (int, float) or ratio not in allowed:
            raise DecisionError(f'{stage or "提案"} replay_ratio 必须为 {allowed}')
        result['replay_ratio'] = ratio
    return result


def decide(status, panel, *, action, decision_id, stage, status_seq, contract_id,
           training_overrides=None):
    allowed = allowed_actions(status, panel, stage=stage, status_seq=status_seq, contract_id=contract_id)
    if action not in allowed:
        raise DecisionError(f'动作 {action} 当前不允许，可选: {list(allowed)}')
    node_id = status.get('node_id') or panel.get('node_id')
    if not node_id or panel.get('node_id') != node_id:
        raise DecisionError('决策缺少一致 node_id')
    evidence = {'panel': panel, 'allowed_actions': list(allowed),
                'job_id': panel.get('latest_job_id'), 'evaluation_seq': panel.get('evaluation_seq')}
    if training_overrides is not None:
        if action != 'continue':
            raise DecisionError('仅 continue 可提出下一轮训练调整')
        evidence['training_overrides'] = training_adjustments(training_overrides, stage=stage)
    return Decision(decision_id, action, node_id, contract_id, status_seq, evidence).as_dict()


def draft_training_contract(root, *, decision_id, template):
    """宿主从最新决策生成新草案，冻结和节点授权仍走原接口。"""
    from . import loop
    from .ledger import Ledger
    with Ledger(root) as ledger:
        rows = ledger.find('loop_decision', decision_id=decision_id)
        if len(rows) != 1 or rows[0] != ledger.rows[-1]:
            raise DecisionError('需要当前账本末尾的唯一调整决策')
        row = rows[0]
        evidence = row.get('evidence') or {}
        if (row.get('action') != 'continue' or row.get('contract_check') is not True
                or row.get('status_seq') != row['seq'] - 1 or not evidence.get('training_overrides')):
            raise DecisionError('缺少已核验的 continue 训练调整')
        # 重新核对最新检查点、面板和动作许可，不信任提案或外部传入的决策内容。
        verified = loop.decide(root, action='continue', decision_id=decision_id,
                               status_seq=row['seq'], contract_id=row['contract_id'],
                               training_overrides=evidence['training_overrides'])
        if (verified['node_id'] != row['node_id'] or verified['evidence'] != evidence
                or template.get('stage') != evidence['panel']['stage']
                or not isinstance(template.get('training'), dict)):
            raise DecisionError('调整决策、正式证据或新模板阶段不一致')
        draft = deepcopy(template)
        draft['contract_id'] = 'pending'
        draft['training'].update(verified['evidence']['training_overrides'])
        return draft
