"""课程节点账本重放与显式恢复计划；查询不写盘、不启动训练。"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile

from .ledger import LedgerError, read_ledger
from .contract import ContractError, load_contract, verify_registry
from .course_decision import build_panel, decide as make_decision


class LoopError(RuntimeError):
    """课程状态不能安全恢复。"""


STAGES = ('S1-A', 'S1-B', 'S2', 'S3', 'S4')


def _pid_alive(pid):
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _artifact_path(root, value):
    path = Path(value)
    return path if path.is_absolute() else root / path


def build_status(root, *, contract_id=None, active_pids=()):
    """从账本和磁盘产物计算状态，不依赖 graph.json。"""
    root = Path(root).resolve()
    rows, ledger_status = read_ledger(root)
    if ledger_status.get('tail_partial'):
        raise LoopError('账本存在未提交尾行，需先显式恢复账本后再查询课程状态')
    if any(row['event'] == 'recovery_registered' for row in rows):
        from .recovery import status
        if contract_id is not None and contract_id != root.name:
            raise LoopError('纠正采集合同身份不符')
        return dict(experiment_id=root.name, contract_id=root.name, nodes=[], frontier=[],
                    status_seq=len(rows), node_id=None, allowed_actions=[],
                    needs_review=[], ledger=ledger_status, recovery=status(root, rows))
    visual = [row for row in rows if row['event'].startswith('visual_subagent_')]
    if rows and len(visual) == len(rows):
        if contract_id is not None and contract_id != root.name:
            raise LoopError('视觉请求账本身份不符')
        return dict(experiment_id=root.name, contract_id=root.name, nodes=[], frontier=[],
                    status_seq=len(rows), node_id=None, allowed_actions=[], needs_review=[],
                    ledger=ledger_status, visual_subagent=visual)
    nodes = {}
    registered_contract = None
    registrations = [row for row in rows if row.get('event') == 'experiment_registered']
    if registrations:
        registered_contract = registrations[0].get('contract')
        if any(row.get('contract') != registered_contract for row in registrations):
            raise LoopError('实验目录绑定了多个合同，需人工复核')
    contract_ref = next((row.get('contract_path') for row in registrations
                         if row.get('contract_path')), None)
    if contract_ref is None and registered_contract:
        candidate = root / 'contracts' / f'{registered_contract}.json'
        if candidate.is_file():
            contract_ref = str(candidate)
    contract_path = Path(contract_ref) if contract_ref else None
    loaded_contract = None
    if contract_path is not None:
        if not contract_path.is_absolute():
            contract_path = root / contract_path
        try:
            loaded_contract = load_contract(contract_path)
        except (ContractError, OSError, ValueError) as error:
            if contract_id or any(row.get('event') == 'node_created' for row in rows):
                raise LoopError(f'合同无法核验，阻断恢复: {error}') from error
    elif any(row.get('event') == 'node_created' for row in rows):
        # 节点事件中的合同文件路径会逐节点核验；不强行假定合同存放位置。
        pass
    live_pids = {int(pid) for pid in active_pids if isinstance(pid, int) and pid > 0}
    for row in rows:
        event = row['event']
        if not event.startswith('node_'):
            continue
        node_id = row.get('node_id')
        if event == 'node_created':
            nodes[node_id] = {'node_id': node_id, 'stage': row['stage'],
                              'parent_node_id': row.get('parent_node_id'),
                              'parent_experiment': row.get('parent_experiment'),
                              'contract_id': row['contract_id'], 'contract': row.get('contract'),
                              'data_manifest': row.get('data_manifest'),
                              'initial_checkpoint': row.get('initial_checkpoint'),
                              'budget': row.get('budget'), 'events': [],
                              'evaluations': [], 'status': 'created'}
        node = nodes.setdefault(node_id, {'node_id': node_id, 'events': [],
                                          'evaluations': [], 'status': 'needs_review'})
        node['events'].append(row)
        if contract_id and node.get('contract_id') != contract_id:
            node['status'] = 'invalid'
        elif event == 'node_started':
            node['attempt'] = row['attempt']
            node['pid'] = row.get('pid')
            node['status'] = 'running' if _pid_alive(row.get('pid')) or row.get('pid') in live_pids else 'stopped_unknown'
        elif event == 'node_evaluated':
            node['evaluations'].append(row)
        elif event == 'node_stopped':
            node.update(status='stopped', stop_reason=row['reason'],
                        best_checkpoint=row.get('best_checkpoint'))
        elif event == 'node_needs_review':
            node.update(status='needs_review', blocker=row['reason'])
        elif event == 'node_rolled_back':
            node['recovery'] = {'checkpoint': row['to_checkpoint'],
                                'replay_ratio': row['replay_ratio'],
                                'decision_id': row['decision_id'], 'training_started': False}
    for node in nodes.values():
        if contract_id and node.get('contract_id') != contract_id:
            node.update(status='invalid', blocker='节点合同编号与请求合同不一致')
        if loaded_contract is not None and node.get('contract_id') != loaded_contract.get('contract_id'):
            node.update(status='invalid', blocker='节点合同编号与实验绑定合同不一致')
        if node.get('contract'):
            node_contract = Path(node['contract'])
            if not node_contract.is_absolute() and not node_contract.exists():
                node_contract = root / node_contract
            try:
                node_contract_value = load_contract(node_contract)
                if node_contract_value.get('contract_id') != node.get('contract_id'):
                    node.update(status='invalid', blocker='节点合同文件编号不一致')
                parent = node_contract_value.get('parent')
                if parent and verify_registry(parent):
                    node.update(status='invalid', blocker='父模型文件已变化，必须新建合同')
            except (ContractError, OSError, ValueError) as error:
                node.update(status='invalid', blocker=f'节点合同核验失败: {error}')
        for field in ('data_manifest', 'initial_checkpoint'):
            value = node.get(field)
            if value:
                path = Path(value)
                if not path.is_absolute():
                    path = root / path
                if not path.exists():
                    node.update(status='needs_review', blocker=f'{field} 产物不存在: {path}')
        stopped_attempts = {event.get('attempt') for event in node['events']
                            if event.get('event') == 'node_stopped'}
        started_attempts = {event.get('attempt') for event in node['events']
                            if event.get('event') == 'node_started'}
        latest_attempt = max(started_attempts, default=None)
        if latest_attempt is not None and latest_attempt not in stopped_attempts:
            start = next(event for event in reversed(node['events'])
                         if event.get('event') == 'node_started'
                         and event.get('attempt') == latest_attempt)
            alive = (_pid_alive(start.get('pid')) or start.get('pid') in live_pids)
            if node.get('status') not in ('invalid', 'needs_review'):
                node['status'] = 'running' if alive else 'stopped_unknown'
        for evaluation in reversed(node['evaluations']):
            if not evaluation.get('valid'):
                continue
            path = Path(evaluation.get('checkpoint', ''))
            if not path.is_absolute():
                path = root / path
            if path.exists():
                node['latest_valid_evaluation'] = evaluation
                node['latest_checkpoint'] = str(path)
                node['metrics'] = evaluation.get('metrics', {})
                node['old_group_metrics'] = evaluation.get('old_group_metrics', {})
                break
            node['status'] = 'needs_review'
            node['blocker'] = f'评测引用的检查点不存在: {path}'
        # 最近一次评测不一定最好；停止决策明确选中的检查点优先。
        if not node.get('best_checkpoint'):
            valid_evaluations = [event for event in node['evaluations']
                                 if event.get('valid') and event.get('checkpoint')
                                 and _artifact_path(root, event['checkpoint']).exists()]
            def score(event):
                metrics = event.get('metrics', {})
                rates = [value.get('perfect_rate') for value in metrics.values()
                         if isinstance(value, dict) and isinstance(value.get('perfect_rate'), (int, float))]
                if not rates:
                    rates = [metrics['perfect_rate']] if isinstance(metrics.get('perfect_rate'), (int, float)) else []
                return min(rates) + .1 * sum(rates) / len(rates) if rates else -1
            if valid_evaluations:
                best = max(valid_evaluations, key=score)
                node['best_checkpoint'] = str(_artifact_path(root, best['checkpoint']))
        created = node.get('events', [{}])[0]
        parent_id = node.get('parent_node_id')
        if node.get('parent_experiment'):
            from .course_node import validate_node_parent
            try:
                node['external_parent'] = validate_node_parent(root, created)
            except (ValueError, OSError, KeyError, RuntimeError, LedgerError, ContractError) as error:
                node.update(status='invalid', blocker=f'外部父节点核验失败: {error}')
        elif parent_id and parent_id not in nodes:
            node.update(status='invalid', blocker=f'父节点不存在: {parent_id}')
        elif created.get('stage') not in STAGES:
            node.update(status='invalid', blocker='课程阶段不在 S1-A 至 S4 顺序中')
        exams = {row.get('exam_id'): row for row in rows if row.get('event') == 'exam_started'}
        for event in node['events']:
            if event['event'] != 'node_evaluated':
                continue
            exam = exams.get(event.get('exam_id'))
            if exam and event.get('contract_id') != node.get('contract_id'):
                node.update(status='invalid', blocker='评测合同与节点合同不一致')
        if node.get('stage') in STAGES:
            from .training_job import read_node_jobs
            jobs = read_node_jobs(root, node['node_id'])
            node['training_jobs'] = jobs['jobs']
            budget = node['budget_used'] = jobs['budget_used']
            limit = float((node.get('budget') or {}).get('wall_hours', 8))
            budget.update(wall_hours_limit=limit, wall_hours_left=max(0.0, limit - budget['wall_hours']),
                          time_limit_reached=budget['wall_hours'] >= limit)
            # 作业完成仅表示训练区间结束，节点仍需评测和显式停止决策。
            conflicts = [job['review_required'] for job in jobs['jobs'] if job.get('review_required')]
            if conflicts:
                node.update(status='needs_review', blocker='；'.join(conflicts))
            if jobs['jobs'] and node['status'] not in ('invalid', 'needs_review', 'stopped', 'completed'):
                latest_job = jobs['jobs'][-1]
                if latest_job['status'] == 'completed':
                    node['status'] = 'waiting_evaluation'
                    node.pop('blocker', None)
                elif latest_job['status'] == 'running':
                    node['status'] = 'running'
                    node.pop('blocker', None)
                else:
                    node.update(status='stopped_unknown', blocker='训练作业尚无完整完成证据')
    ordered = sorted(nodes.values(), key=lambda item: (STAGES.index(item.get('stage'))
                     if item.get('stage') in STAGES else len(STAGES), item['node_id']))
    advanced_rows = [event for node in ordered for event in node['events']
                     if event['event'] == 'node_advanced']
    for event in advanced_rows:
        current = nodes.get(event['node_id'], {})
        if event.get('next_experiment'):
            from .course_node import validate_node_parent
            try:
                child_root = Path(event['next_experiment'])
                if not child_root.is_absolute() or child_root.resolve() == root:
                    raise ValueError('外部子实验必须使用不同目录的绝对路径')
                child_rows, child_state = read_ledger(child_root)
                children = [r for r in child_rows if r['event'] == 'node_created']
                registrations = [r for r in child_rows if r['event'] == 'experiment_registered']
                if child_state['tail_partial'] or len(children) != 1 or len(registrations) != 1:
                    raise ValueError('外部子实验尚无唯一完整登记节点')
                child = children[0]
                registration = registrations[0]
                if (child['node_id'] != event['next_node_id']
                        or registration.get('node_id') != child['node_id']
                        or registration['contract'] != child['contract_id']
                        or _artifact_path(child_root, registration.get('contract_path', '')).resolve()
                        != _artifact_path(child_root, child['contract']).resolve()):
                    raise ValueError('外部子节点与推进目标或登记合同不一致')
                evidence = validate_node_parent(child_root, child)
                if evidence['parent_experiment'] != str(root) or evidence['advance_seq'] != event['seq']:
                    raise ValueError('外部子节点未绑定本次父推进事件')
                if current.get('status') == 'stopped':
                    current['status'] = 'completed'
            except (ValueError, OSError, KeyError, RuntimeError, LedgerError, ContractError) as error:
                current.update(status='invalid', blocker=f'外部子节点核验失败: {error}')
            continue
        next_node = nodes.get(event.get('next_node_id'))
        if next_node is None:
            current.update(status='invalid', blocker='推进事件引用的下一节点不存在')
        elif (current.get('stage') in STAGES and next_node.get('stage') in STAGES
              and STAGES.index(next_node['stage']) != STAGES.index(current['stage']) + 1):
            current.update(status='invalid', blocker='节点推进违反课程阶段顺序')
        elif current.get('status') == 'stopped' and next_node.get('parent_node_id') == current.get('node_id'):
            current['status'] = 'completed'
    frontier = []
    for node in ordered:
        if node['status'] != 'created':
            continue
        parent_id = node.get('parent_node_id')
        if node.get('parent_experiment'):
            if not node.get('external_parent'):
                continue
        elif parent_id:
            parent = nodes.get(parent_id, {})
            explicitly_advanced = any(event.get('event') == 'node_advanced'
                                      and event.get('next_node_id') == node['node_id']
                                      for event in parent.get('events', []))
            if not explicitly_advanced or parent.get('status') != 'completed':
                continue
        elif node.get('stage') != STAGES[0]:
            continue
        frontier.append(node['node_id'])
    current = next((n for n in reversed(ordered) if n.get('status') != 'completed'), None)
    return {'experiment_id': root.name, 'ledger': ledger_status,
            'status_seq': max((r.get('seq', 0) for r in rows), default=0),
            'node_id': current.get('node_id') if current else None, 'nodes': ordered,
            'contract_id': loaded_contract.get('contract_id') if loaded_contract else registered_contract,
            'frontier': frontier, 'blockers': [n for n in ordered
                if n['status'] in ('needs_review', 'invalid', 'stopped_unknown')]}


def decide(root, *, action, decision_id, panel=None, status_seq, contract_id=None,
           training_overrides=None):
    """校验一次正式决策；ledger 事件由上层账本协调器追加。"""
    status = build_status(root, contract_id=contract_id)
    node = next((n for n in status['nodes'] if n['node_id'] == status.get('node_id')), None)
    if node is None:
        raise LoopError('没有可决策的当前节点')
    if node.get('recovery'):
        raise LoopError('已授权回滚，需使用新合同节点，不得继续旧合同')
    panel = build_panel(root, node_id=node['node_id'])
    return make_decision(status, panel, action=action, decision_id=decision_id,
                         stage=node['stage'], status_seq=status_seq,
                         contract_id=contract_id or node['contract_id'],
                         training_overrides=training_overrides)


def authorize_recovery(root, *, action, decision_id, status_seq, contract_id,
                       child_contract_path=None, next_experiment=None, role_guard=None):
    """锁内授权新合同恢复；不创建子节点，也不启动训练。"""
    from .ledger import Ledger
    from .course_decision import recovery_evidence
    from .course_node import validate_recovery_contract
    root = Path(root).resolve()
    with Ledger(root) as ledger:
        status = build_status(root, contract_id=contract_id)
        if status['status_seq'] != status_seq or status['contract_id'] != contract_id:
            raise LoopError('恢复授权状态已过期或合同不一致')
        node_id = status['node_id']
        node = next(n for n in status['nodes'] if n['node_id'] == node_id)
        if node['status'] != 'stopped':
            raise LoopError('恢复授权前必须显式停止当前节点')
        if any(r['event'] == 'loop_decision' and r.get('node_id') == node_id
               and r.get('action') in ('rollback', 'confirmation_callback') for r in ledger.rows):
            raise LoopError('节点已授权恢复，禁止重复或分叉授权')
        evidence = recovery_evidence(root, action=action, node_id=node_id)
        if role_guard is not None:
            role_guard()
        if evidence.get('review_required'):
            return ledger.add('node_needs_review', node_id=node_id, review_id=decision_id,
                              reason='第二次确认失败，停止该阶段并人工复核', evidence=evidence)
        if not child_contract_path or not next_experiment:
            raise LoopError('恢复授权须提供已冻结的新合同和目标实验目录')
        child_path = Path(child_contract_path).resolve()
        child = load_contract(child_path)
        target = Path(next_experiment).resolve()
        if (target == root or (target / 'events.jsonl').exists()
                or child.get('parent_experiment') != str(root)
                or child.get('parent_node_id') != node_id
                or child['contract_id'] == contract_id):
            raise LoopError('新合同父绑定或目标目录无效')
        parent = load_contract(_artifact_path(root, node['contract']))
        validate_recovery_contract(parent, child, checkpoint=evidence['to_checkpoint'],
                                   child_root=target, action=action)
        evidence.update(next_node_id=child['node_id'], next_experiment=str(target),
                        child_contract_path=str(child_path), child_contract=child)
        decision = ledger.add('loop_decision', node_id=node_id, decision_id=decision_id,
                              action=action, evidence=evidence, contract_check=True,
                              status_seq=status_seq, contract_id=contract_id)
        if action == 'rollback':
            ledger.add('node_rolled_back', node_id=node_id, decision_id=decision_id,
                       from_checkpoint=evidence['from_checkpoint'],
                       to_checkpoint=evidence['to_checkpoint'], replay_ratio=evidence['replay_ratio'])
        return decision


def resume(root, *, contract_id=None, active_pids=()):
    """显式重建缓存并返回计划，不触发训练、评测或节点推进。"""
    root = Path(root).resolve()
    status = build_status(root, contract_id=contract_id, active_pids=active_pids)
    plan = {'status': status, 'actions': [], 'training_started': False,
            'evaluation_started': False, 'advanced_automatically': False}
    for node in status['nodes']:
        if node['status'] == 'stopped_unknown':
            plan['actions'].append({'node_id': node['node_id'], 'action': '人工核对进程与产物'})
        elif node['status'] in ('needs_review', 'invalid'):
            plan['actions'].append({'node_id': node['node_id'], 'action': '阻塞并人工复核'})
    cache = root / 'graph.json'
    with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=root,
                                     prefix='.graph.', suffix='.tmp', delete=False) as stream:
        json.dump(status, stream, indent=2, ensure_ascii=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
        temporary = Path(stream.name)
    temporary.replace(cache)
    return plan


def main(argv=None):
    parser = argparse.ArgumentParser(description='只讀课程状态与显式恢复计划')
    parser.add_argument('action', choices=('status', 'resume', 'decide'))
    parser.add_argument('experiment_dir')
    parser.add_argument('--contract-id')
    parser.add_argument('--active-pid', action='append', type=int, default=[])
    parser.add_argument('--decision-id')
    parser.add_argument('--decision-action')
    parser.add_argument('--panel')
    parser.add_argument('--status-seq', type=int)
    args = parser.parse_args(argv)
    if args.action == 'decide':
        if not all((args.decision_id, args.decision_action, args.panel, args.status_seq is not None)):
            parser.error('decide 需要 --decision-id、--decision-action、--panel、--status-seq')
        panel = json.loads(Path(args.panel).read_text(encoding='utf-8'))
        result = decide(args.experiment_dir, action=args.decision_action,
                        decision_id=args.decision_id, panel=panel,
                        status_seq=args.status_seq, contract_id=args.contract_id)
    else:
        result = (build_status(args.experiment_dir, contract_id=args.contract_id,
                               active_pids=args.active_pid) if args.action == 'status'
                  else resume(args.experiment_dir, contract_id=args.contract_id,
                              active_pids=args.active_pid))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
