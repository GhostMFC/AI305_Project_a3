"""教师案件预算、授权和正式纠正准入。"""

from __future__ import annotations

import json
from pathlib import Path

from .ledger import Ledger, read_ledger


DIAGNOSIS_LIMIT = 3
SUCCESS_TELEOP_LIMIT = 2
ATTEMPT_LIMIT = 6


class TeacherCaseError(ValueError):
    """案件身份、预算或审计证据不满足课程要求。"""


def _same_event(existing, fields):
    return all(existing.get(key) == value for key, value in fields.items())


def _idempotent_add(ledger, event, unique_field, **fields):
    existing = ledger.find(event, **{unique_field: fields[unique_field]})
    if not existing:
        return ledger.add(event, **fields)
    if len(existing) != 1 or not _same_event(existing[0], fields):
        raise TeacherCaseError(f'{event} 幂等键已绑定不同内容: {fields[unique_field]}')
    return existing[0]


def _node_row(rows):
    nodes = [row for row in rows if row['event'] == 'node_created']
    if len(nodes) != 1:
        raise TeacherCaseError('教师案件要求实验目录恰有一个课程节点')
    return nodes[0]


def _stage_chain(root, stage):
    """沿 parent_experiment 只累计同阶段节点；同阶段 callback 不清零。"""
    current = Path(root).resolve()
    seen = set()
    chain = []
    child = None
    while current not in seen:
        seen.add(current)
        rows, status = read_ledger(current)
        if status['tail_partial']:
            raise TeacherCaseError(f'账本存在未提交尾行: {current}')
        node = _node_row(rows)
        if not chain and child is None and node.get('stage') != stage:
            raise TeacherCaseError('请求阶段与当前节点不一致')
        contract_path = (current / node['contract']).resolve()
        contract = _load_json(contract_path, '冻结合同')
        registrations = [row for row in rows if row['event'] == 'experiment_registered']
        if (len(registrations) != 1
                or registrations[0].get('contract') != node['contract_id']
                or (current / registrations[0].get('contract_path', '')).resolve() != contract_path
                or any(contract.get(key) != node.get(key) for key in
                       ('node_id', 'stage', 'contract_id', 'parent_node_id', 'parent_experiment'))):
            raise TeacherCaseError('冻结合同、节点及实验登记身份不一致')
        if child is not None:
            child_root, child_node, child_contract = child
            _validate_parent_edge(current, rows, node, contract,
                                  child_root, child_node, child_contract)
        if node.get('stage') == stage:
            chain.append((current, rows, node))
        parent = node.get('parent_experiment')
        if not parent:
            if node.get('parent_node_id') is not None:
                raise TeacherCaseError('父节点缺少冻结 parent_experiment')
            break
        if not Path(parent).is_absolute():
            raise TeacherCaseError('parent_experiment 必须是绝对目录')
        child = (current, node, contract)
        current = Path(parent).resolve()
        if current in seen:
            raise TeacherCaseError('parent_experiment 链存在循环')
    return chain


def _validate_parent_edge(root, rows, node, contract, child_root, child, child_contract):
    if child.get('parent_node_id') != node['node_id']:
        raise TeacherCaseError('冻结父节点身份不一致')
    stops = [row for row in rows if row['event'] == 'node_stopped'
             and row.get('node_id') == node['node_id']]
    starts = [row for row in rows if row['event'] == 'node_started'
              and row.get('node_id') == node['node_id']]
    if not stops or not starts or stops[-1]['attempt'] != starts[-1]['attempt']:
        raise TeacherCaseError('父节点最新尝试未停止')
    stop = stops[-1]
    checkpoint = (root / stop['best_checkpoint']).resolve()
    if (not checkpoint.exists() or checkpoint !=
            (child_root / child_contract['training']['initial_checkpoint']).resolve()):
        raise TeacherCaseError('子节点初始权重未绑定父停止检查点')
    if not any(row['event'] == 'node_evaluated' and row.get('valid') is True
               and row.get('node_id') == node['node_id'] and row['seq'] < stop['seq']
               and (root / row['checkpoint']).resolve() == checkpoint for row in rows):
        raise TeacherCaseError('父停止检查点缺少有效评测')
    if any(row['seq'] > stop['seq'] and row['event'] in
           ('node_started', 'node_rolled_back', 'node_needs_review') for row in rows):
        raise TeacherCaseError('父节点停止后存在未解决活动')
    same_stage = node['stage'] == child['stage']
    action = 'callback' if same_stage else 'advance'
    decisions = [row for row in rows if row['event'] == 'loop_decision'
                 and row.get('node_id') == node['node_id'] and row.get('action') == action
                 and row.get('contract_check') is True
                 and row.get('evidence', {}).get('next_node_id') == child['node_id']
                 and row.get('evidence', {}).get('next_experiment') == str(child_root)]
    if same_stage:
        if (contract.get('callback_of') or child_contract.get('callback_of') != node['node_id']
                or child_contract.get('callback_index') != 1 or len(decisions) != 1):
            raise TeacherCaseError('同阶段回调须有唯一 manager 授权且最多一次')
        factor = child_contract.get('changed_factor')
        before = dict(contract.get('training', {}))
        after = dict(child_contract.get('training', {}))
        before.pop('initial_checkpoint', None)
        after.pop('initial_checkpoint', None)
        changed = {key for key in before.keys() | after.keys() if before.get(key) != after.get(key)}
        if not factor or changed != {factor}:
            raise TeacherCaseError('同阶段回调必须且只能改变声明的训练因素')
        for key in ('data_manifest', 'panels', 'budget', 'parent'):
            if contract.get(key) != child_contract.get(key):
                raise TeacherCaseError(f'同阶段回调不能额外改变 {key}')
    else:
        from .course_node import validate_node_parent
        validate_node_parent(child_root, child)


def stage_budget(root, stage):
    diagnoses = attempts = successes = 0
    wall_seconds = compute_seconds = 0.0
    for _path, rows, _node in _stage_chain(root, stage):
        formal_cases = {row['case_id'] for row in rows
                        if row['event'] == 'teacher_case_registered'
                        and row.get('case_kind') == 'formal_failure'}
        rows = [row for row in rows if row.get('case_id') in formal_cases]
        diagnoses += sum(row['event'] == 'teacher_diagnosis_completed' and row.get('valid') is True
                         for row in rows)
        teleop = [row for row in rows if row['event'] == 'teacher_teleop_attempted']
        attempts += len({row['attempt_id'] for row in rows
                         if row['event'] in ('teacher_teleop_started', 'teacher_teleop_attempted')})
        successes += len({row['attempt_id'] for row in rows if row['event'] == 'teleop_approved'})
        wall_seconds += sum(float(row.get('wall_seconds', 0)) for row in teleop)
        compute_seconds += sum(float(row.get('compute_seconds', 0)) for row in teleop)
    return {'valid_diagnoses': diagnoses, 'successful_teleops': successes,
            'total_attempts': attempts, 'wall_seconds': wall_seconds,
            'compute_seconds': compute_seconds,
            'diagnoses_remaining': max(0, DIAGNOSIS_LIMIT - diagnoses),
            'successful_teleops_remaining': max(0, SUCCESS_TELEOP_LIMIT - successes),
            'attempts_remaining': max(0, ATTEMPT_LIMIT - attempts)}


def register_case(root, *, case_id, checkpoint, case_kind, failure_seed, archive_case=None):
    root = Path(root).resolve()
    rows, _ = read_ledger(root)
    node = _node_row(rows)
    if case_kind == 'formal_failure' and not 24000 <= int(failure_seed) <= 24999:
        raise TeacherCaseError('formal_failure seed 必须位于 24000..24999')
    with Ledger(root) as ledger:
        return _idempotent_add(
            ledger, 'teacher_case_registered', 'case_id', case_id=case_id,
            node_id=node['node_id'], stage=node['stage'], checkpoint=str(checkpoint),
            case_kind=case_kind, failure_seed=int(failure_seed), archive_case=archive_case)


def authorize_diagnosis(root, *, case_id, authorization_id, manager_decision_id):
    root = Path(root).resolve()
    rows, _ = read_ledger(root)
    case = next((row for row in rows if row['event'] == 'teacher_case_registered'
                 and row['case_id'] == case_id), None)
    if case is None:
        raise TeacherCaseError('案件未登记')
    with Ledger(root) as ledger:
        return _idempotent_add(ledger, 'teacher_diagnosis_authorized', 'authorization_id',
                               authorization_id=authorization_id, case_id=case_id,
                               manager_decision_id=manager_decision_id)


def record_diagnosis(root, *, diagnosis_id, case_id, authorization_id, evidence,
                     valid, wall_seconds=0.0, compute_seconds=0.0,
                     archive_service=None, archive=None, proposal=None):
    if valid:
        from .archive_service import ArchiveService
        if not isinstance(archive_service, ArchiveService):
            raise TeacherCaseError('有效诊断必须通过当前 ArchiveService 会话重新核验')
        checked, _ = archive_service.op_diagnosis_check(archive, proposal)
        if checked.get('binding_complete') is not True or checked.get('reference_check') != 'passed':
            raise TeacherCaseError('当前会话诊断证据不足')
        evidence = checked
    if float(wall_seconds) < 0 or float(compute_seconds) < 0:
        raise TeacherCaseError('诊断耗时和算力不能为负数')
    with Ledger(root) as ledger:
        fields = dict(diagnosis_id=diagnosis_id,
            case_id=case_id, authorization_id=authorization_id, valid=valid,
            evidence=dict(evidence), wall_seconds=float(wall_seconds),
            compute_seconds=float(compute_seconds))
        if ledger.find('teacher_diagnosis_completed', diagnosis_id=diagnosis_id):
            return _idempotent_add(ledger, 'teacher_diagnosis_completed', 'diagnosis_id', **fields)
        return ledger.add('teacher_diagnosis_completed', diagnosis_service=archive_service,
                          diagnosis_archive=archive, diagnosis_proposal=proposal, **fields)


def authorize_teleop(root, *, case_id, authorization_id, manager_decision_id):
    root = Path(root).resolve()
    rows, _ = read_ledger(root)
    case = next((row for row in rows if row['event'] == 'teacher_case_registered'
                 and row['case_id'] == case_id), None)
    if case is None:
        raise TeacherCaseError('案件未登记')
    with Ledger(root) as ledger:
        return _idempotent_add(ledger, 'teacher_teleop_authorized', 'authorization_id',
                               authorization_id=authorization_id, case_id=case_id,
                               manager_decision_id=manager_decision_id)


def start_teleop_attempt(root, *, attempt_id, case_id, authorization_id):
    """创建仿真分支前占用尝试额度，重启不会把未完成尝试抹去。"""
    with Ledger(root) as ledger:
        return _idempotent_add(ledger, 'teacher_teleop_started', 'attempt_id',
                               attempt_id=attempt_id, case_id=case_id,
                               authorization_id=authorization_id)


def record_teleop_attempt(root, *, attempt_id, case_id, authorization_id, success,
                          wall_seconds, compute_seconds, artifacts=None):
    if float(wall_seconds) < 0 or float(compute_seconds) < 0:
        raise TeacherCaseError('遥操耗时和算力不能为负数')
    fields = dict(attempt_id=attempt_id, case_id=case_id, authorization_id=authorization_id,
                  success=success, wall_seconds=float(wall_seconds),
                  compute_seconds=float(compute_seconds))
    if artifacts is not None:
        fields['artifacts'] = list(artifacts)
    with Ledger(root) as ledger:
        return _idempotent_add(ledger, 'teacher_teleop_attempted', 'attempt_id', **fields)


def _check_budget(ledger, case_id, key, *, consume=True):
    cases = ledger.find('teacher_case_registered', case_id=case_id)
    if len(cases) != 1:
        raise TeacherCaseError('案件未登记')
    case = cases[0]
    if consume and case['case_kind'] == 'formal_failure':
        if stage_budget(ledger.root, case['stage'])[key] <= 0:
            raise TeacherCaseError(f'本阶段预算已用尽: {key}')


def validate_approval_artifacts(event):
    """必须由遥操模块重新审计磁盘轨迹；缺少接口时关闭正式准入。"""
    try:
        from .teleop import audit_saved_pair
    except ImportError as error:
        raise TeacherCaseError('正式准入尚缺 teleop.audit_saved_pair 实际轨迹重审接口') from error
    try:
        result = audit_saved_pair(event['trajectory_a'], event['trajectory_b'])
    except (ValueError, OSError, KeyError, TypeError) as error:
        raise TeacherCaseError(f'实际双轨审计失败: {error}') from error
    if not isinstance(result, dict) or result.get('ok') is not True:
        raise TeacherCaseError('两条实际轨迹程序重审未通过')
    # 直接写账本也经过此入口，案件身份只取已登记记录。
    rows, status = read_ledger(event['approval_experiment'])
    cases = [row for row in rows if row['event'] == 'teacher_case_registered'
             and row.get('case_id') == event['case_id']]
    if status['tail_partial'] or len(cases) != 1:
        raise TeacherCaseError('批准需要唯一且完整提交的案件登记')
    registered = cases[0].get('archive_case')
    if (not isinstance(registered, dict)
            or any(not isinstance(registered.get(key), str) or not registered[key].strip()
                   for key in ('archive_id', 'checkpoint', 'task'))
            or any(type(registered.get(key)) is not int
                   for key in ('seed', 'repeat', 'attempt'))
            or registered['repeat'] < 1 or registered['attempt'] < 1):
        raise TeacherCaseError('登记案件缺少完整档案身份')
    if (result.get('case') != registered
            or registered['checkpoint'] != cases[0]['checkpoint']
            or registered['seed'] != cases[0]['failure_seed']):
        raise TeacherCaseError('实际双轨与登记案件完整身份不同')
    if _load_json(event['program_audit'], '保存的程序审计') != result:
        raise TeacherCaseError('保存的审计与当前实际双轨重审结果不同')
    if Path(event['trajectory_a']).resolve() == Path(event['trajectory_b']).resolve():
        raise TeacherCaseError('两条轨迹必须是独立产物')
    review = _load_json(event['teacher_review'], '教师审查')
    receipt_path = Path(event.get('host_receipt', '')).resolve()
    experiment = Path(event.get('approval_experiment', '')).resolve()
    if receipt_path.parent != experiment / 'model_calls':
        raise TeacherCaseError('模型回执必须来自实验宿主 model_calls 目录')
    receipt = _load_json(receipt_path, '宿主模型回执')
    if (receipt.get('role') != 'teacher' or receipt.get('provider') != 'yundou-gpt'
            or receipt.get('actual_model') != 'gpt-6.3-astra'
            or receipt.get('case_id') != event['case_id']
            or receipt.get('session_id') != review.get('session_id')
            or receipt.get('call_id') != review.get('call_id')
            or not receipt.get('time')):
        raise TeacherCaseError('宿主实际角色、模型、案件、会话或调用不匹配')
    try:
        content = receipt['structured_result'][0]['message']['content']
        returned_review = json.loads(content)
    except (KeyError, IndexError, TypeError, json.JSONDecodeError) as error:
        raise TeacherCaseError('宿主回执没有结构化审查结果') from error
    if returned_review != review:
        raise TeacherCaseError('教师审查与宿主实际响应不一致')
    expected = {str(Path(event[key]).resolve()) for key in ('trajectory_a', 'trajectory_b')}
    if (review.get('model') != 'GPT-6.3 Astra' or review.get('approved') is not True
            or not review.get('session_id') or not review.get('call_id')
            or review.get('case_id') != event['case_id']
            or review.get('attempt_id') != event['attempt_id']
            or {str(Path(p).resolve()) for p in review.get('trajectories', [])} != expected):
        raise TeacherCaseError('教师实际调用审查未绑定案件、尝试和双轨产物')
    validate_export(event)
    return result


def validate_export(event):
    """复用真实三路视频与 float32 映射核验，返回清单所需统计。"""
    try:
        from .teleop import validate_saved_export
        result = validate_saved_export(event['trajectory_a'], event['trajectory_b'],
                                       event['dataset_path'])
    except (ImportError, ValueError, OSError, KeyError, TypeError) as error:
        raise TeacherCaseError(f'实际双轨导出核验失败: {error}') from error
    if not isinstance(result, dict) or result.get('ok') is not True:
        raise TeacherCaseError(f'实际三路视频与双轨导出核验未通过: {result}')
    if (type(result.get('episodes')) is not int or result['episodes'] != 2
            or type(result.get('frames')) is not int or result['frames'] <= 0):
        raise TeacherCaseError('实际双轨导出统计无效')
    return {'episode_count': result['episodes'], 'frame_count': result['frames']}


def _load_json(path, label):
    path = Path(path).resolve()
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as error:
        raise TeacherCaseError(f'无法读取{label}: {path}: {error}') from error
    if not isinstance(value, dict):
        raise TeacherCaseError(f'{label}必须是 JSON 对象')
    return value


def approve_teleop(root, *, approval_id, case_id, attempt_id, trajectory_a, trajectory_b,
                   program_audit, teacher_review, manager_authorization, dataset_path,
                   host_receipt=None):
    root = Path(root).resolve()
    if host_receipt is None:
        raise TeacherCaseError('缺少宿主实际模型调用回执')
    with Ledger(root) as ledger:
        return _idempotent_add(
            ledger, 'teleop_approved', 'approval_id', approval_id=approval_id, case_id=case_id,
            attempt_id=attempt_id, trajectory_a=str(Path(trajectory_a).resolve()),
            trajectory_b=str(Path(trajectory_b).resolve()),
            program_audit=str(Path(program_audit).resolve()),
            teacher_review=str(Path(teacher_review).resolve()), teacher_model='GPT-6.3 Astra',
            host_receipt=str(Path(host_receipt).resolve()),
            approval_experiment=str(root),
            manager_authorization=manager_authorization,
            dataset_path=str(Path(dataset_path).resolve()))
