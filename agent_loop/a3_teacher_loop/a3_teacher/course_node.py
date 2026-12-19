"""显式登记课程节点，每个实验目录只绑定一份冻结合同。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .contract import load_contract, validate_course_training
from .course_manifest import load_manifest
from .ledger import Ledger, read_ledger


STAGES = ('S1-A', 'S1-B', 'S2', 'S3', 'S4')


class NodeError(ValueError):
    """节点身份或前置证据不一致。"""


def _path(root, value):
    path = Path(value)
    return (path if path.is_absolute() else root / path).resolve()


def validate_recovery_contract(parent, child, *, checkpoint, child_root, action):
    """身份字段可以换新，其余合同只允许声明的一项实际差异。"""
    if child['stage'] != parent['stage'] or child['node_id'] == parent['node_id']:
        raise NodeError('恢复须使用同阶段新节点')
    marker = 'callback_of' if action == 'confirmation_callback' else 'rollback_of'
    if child.get(marker) != parent['node_id']:
        raise NodeError('恢复合同未绑定父节点')
    if action == 'confirmation_callback' and (parent.get('callback_of') or child.get('callback_index') != 1):
        raise NodeError('同阶段确认回调最多一次')
    if action == 'confirmation_callback' and child.get('rollback_of') != parent.get('rollback_of'):
        raise NodeError('确认回调不得改写已有回滚历史')
    if action == 'rollback' and any(child.get(k) != parent.get(k) for k in ('callback_of', 'callback_index')):
        raise NodeError('回滚不得清零确认回调次数')
    if _path(Path(child_root), child['training']['initial_checkpoint']) != Path(checkpoint).resolve():
        raise NodeError('恢复合同检查点与程序选定目标不一致')
    identity = {'contract_id', 'created_at', 'node_id', 'parent_node_id', 'parent_experiment',
                'callback_of', 'callback_index', 'rollback_of', 'changed_factor',
                'initial_checkpoint_registry'}
    changes = {k for k in set(parent) | set(child) if k not in identity | {'training'}
               and parent.get(k) != child.get(k)}
    changes.update(k for k in set(parent['training']) | set(child['training'])
                   if k != 'initial_checkpoint' and parent['training'].get(k) != child['training'].get(k))
    factor = child.get('changed_factor')
    # 数据清单及其文件快照共同描述一个数据因素，面板和预算不能借回调改写。
    if 'data_manifest_record' in changes:
        changes.remove('data_manifest_record')
        changes.add('data_manifest')
    if factor not in ('lr', 'replay_ratio', 'data_manifest', 'phase_weights') or changes != {factor}:
        raise NodeError('恢复合同必须实际且仅变更一项允许因素，不能改冻结面板或预算')
    if action == 'rollback':
        expected = (.8, .9) if parent['stage'] == 'S4' else (.5, .65)
        if (parent['stage'] == 'S1-A' or factor != 'replay_ratio'
                or (parent['training']['replay_ratio'], child['training']['replay_ratio']) != expected):
            raise NodeError('回滚只能按阶段提高一次回放比例')


def validate_recovery_event(root, rows, row):
    """供 Ledger.add 在写入前核验，不能放到只读重放里递归调用。"""
    from .course_decision import recovery_evidence
    root = Path(root).resolve()
    node_id = row.get('node_id')
    decisions = [r for r in rows if r.get('node_id') == node_id and r['event'] == 'loop_decision'
                 and r.get('action') in ('rollback', 'confirmation_callback')]
    if row['event'] == 'node_rolled_back':
        if len(decisions) != 1 or decisions[0]['action'] != 'rollback' or decisions[0]['decision_id'] != row['decision_id']:
            raise NodeError('回滚事件缺少唯一授权')
        if any(r['event'] == 'node_rolled_back' and r.get('node_id') == node_id for r in rows):
            raise NodeError('回滚事件已登记')
        if any(row.get(k) != decisions[0]['evidence'].get(k)
               for k in ('from_checkpoint', 'to_checkpoint', 'replay_ratio')):
            raise NodeError('回滚事件与授权不一致')
        return
    if row['event'] != 'loop_decision' or row.get('action') not in ('rollback', 'confirmation_callback'):
        return
    if decisions or row.get('status_seq') != max((r['seq'] for r in rows), default=0):
        raise NodeError('恢复授权重复或状态已过期')
    evidence = recovery_evidence(root, action=row['action'], node_id=node_id)
    supplied = row.get('evidence', {})
    if evidence.get('review_required') or any(supplied.get(k) != v for k, v in evidence.items()):
        raise NodeError('恢复授权没有真实失败依据')
    nodes = [r for r in rows if r['event'] == 'node_created' and r.get('node_id') == node_id]
    if len(nodes) != 1 or row.get('contract_id') != nodes[0]['contract_id'] or row.get('contract_check') is not True:
        raise NodeError('恢复授权合同绑定不一致')
    parent = load_contract(_path(root, nodes[0]['contract']))
    starts = [r for r in rows if r.get('node_id') == node_id and r['event'] == 'node_started']
    stops = [r for r in rows if r.get('node_id') == node_id and r['event'] == 'node_stopped']
    if not starts or not stops or starts[-1]['attempt'] != stops[-1]['attempt']:
        raise NodeError('恢复授权前必须停止当前尝试')
    child = load_contract(supplied['child_contract_path'])
    target = Path(supplied['next_experiment'])
    if (not target.is_absolute() or target.resolve() == root or (target / 'events.jsonl').exists()
            or child != supplied.get('child_contract') or child['node_id'] != supplied.get('next_node_id')
            or child.get('parent_experiment') != str(root) or child.get('parent_node_id') != node_id
            or child['contract_id'] == parent['contract_id']):
        raise NodeError('恢复授权的子合同或目录绑定不一致')
    validate_recovery_contract(parent, child, checkpoint=evidence['to_checkpoint'],
                               child_root=target, action=row['action'])


def validate_external_parent(parent_root, *, child_contract, child_root):
    """读取父实验真实证据，核对冻结来源与显式推进目标。"""
    parent_root = Path(parent_root).resolve()
    child_root = Path(child_root).resolve()
    if parent_root == child_root:
        raise NodeError('外部父节点必须使用不同实验目录')
    frozen_parent = child_contract.get('parent_experiment')
    if not frozen_parent or not Path(frozen_parent).is_absolute() or Path(frozen_parent).resolve() != parent_root:
        raise NodeError('子合同必须冻结父实验绝对路径')
    rows, state = read_ledger(parent_root)
    if state['tail_partial']:
        raise NodeError('父账本存在未提交尾行')
    registrations = [r for r in rows if r['event'] == 'experiment_registered']
    nodes = [r for r in rows if r['event'] == 'node_created']
    if len(registrations) != 1 or len(nodes) != 1:
        raise NodeError('父实验必须恰有一个登记和一个节点')
    parent = nodes[0]
    parent_id = child_contract.get('parent_node_id')
    if not parent_id or parent['node_id'] != parent_id:
        raise NodeError('父节点身份不一致')
    contract_path = _path(parent_root, parent['contract'])
    contract = load_contract(contract_path)
    validate_course_training(contract)
    registration = registrations[0]
    if (registration['contract'] != contract['contract_id']
            or parent['contract_id'] != contract['contract_id']
            or contract['node_id'] != parent_id or contract['stage'] != parent['stage']):
        raise NodeError('父合同绑定不一致')
    if not registration.get('contract_path') or _path(parent_root, registration['contract_path']) != contract_path:
        raise NodeError('父实验登记必须绑定真实合同路径')
    stage = child_contract.get('stage')
    callback = child_contract.get('callback_of') == parent_id
    rollback = child_contract.get('rollback_of') == parent_id
    recovery = callback or rollback
    if not recovery and (stage not in STAGES or STAGES.index(stage) != STAGES.index(parent['stage']) + 1):
        raise NodeError('仅支持相邻下一阶段；同阶段回调需声明一次单因素变更')
    relevant = [r for r in rows if r.get('node_id') == parent_id]
    stops = [r for r in relevant if r['event'] == 'node_stopped']
    starts = [r for r in relevant if r['event'] == 'node_started']
    if not stops or not starts or stops[-1]['attempt'] != starts[-1]['attempt']:
        raise NodeError('父节点最新训练尝试没有对应停止事件')
    stop = stops[-1]
    recovery_result = None
    if recovery:
        from .course_decision import recovery_evidence
        action = 'confirmation_callback' if callback else 'rollback'
        recovery_result = recovery_evidence(parent_root, action=action, node_id=parent_id)
        if recovery_result.get('review_required'):
            raise NodeError('第二次确认失败必须人工复核')
        validate_recovery_contract(contract, child_contract,
                                   checkpoint=recovery_result['to_checkpoint'],
                                   child_root=child_root, action=action)
        callbacks = [r for r in relevant if r['event'] == 'loop_decision'
                      and r.get('action') in ('confirmation_callback', 'rollback')]
        if len(callbacks) != 1:
            raise NodeError('同阶段只能授权一个恢复目标')
        callbacks = [r for r in callbacks if r.get('action') == action
                      and r.get('contract_check') is True
                      and (r.get('evidence') or {}).get('next_node_id') == child_contract['node_id']
                      and (r.get('evidence') or {}).get('next_experiment') == str(child_root)
                      and (r.get('evidence') or {}).get('child_contract') == child_contract
                      and all((r.get('evidence') or {}).get(k) == v for k, v in recovery_result.items())]
        if len(callbacks) != 1 or callbacks[0]['seq'] <= stop['seq']:
            raise NodeError('确认回调缺少绑定目标的唯一停止后授权')
        if rollback:
            rolled = [r for r in relevant if r['event'] == 'node_rolled_back'
                      and r.get('decision_id') == callbacks[0]['decision_id']]
            if len(rolled) != 1 or any(rolled[0].get(k) != recovery_result[k]
                                     for k in ('from_checkpoint', 'to_checkpoint', 'replay_ratio')):
                raise NodeError('回滚比例与检查点必须实际落账')
    advances = [r for r in relevant if r['event'] == 'node_advanced']
    if not recovery and len(advances) != 1:
        raise NodeError('父节点必须有唯一显式推进事件')
    advance = advances[0] if advances else None
    if not recovery and (advance.get('next_node_id') != child_contract['node_id']
            or not advance.get('next_experiment')
            or not Path(advance['next_experiment']).is_absolute()
            or Path(advance['next_experiment']).resolve() != child_root
            or advance['seq'] <= stop['seq']):
        raise NodeError('父推进事件的子节点或子实验路径不匹配')
    decisions = [] if recovery else [r for r in relevant if r['event'] == 'loop_decision'
                 and r.get('decision_id') == advance['decision_id']
                 and r.get('action') == 'advance' and r['seq'] < advance['seq']]
    if not recovery and (len(decisions) != 1 or decisions[0].get('contract_check') is not True):
        raise NodeError('父推进事件缺少合同核验通过的推进决策')
    if any(r['event'] in (('node_needs_review', 'node_started') if rollback else
                         ('node_needs_review', 'node_started', 'node_rolled_back'))
           and r['seq'] > stop['seq'] for r in relevant):
        raise NodeError('父节点停止后存在未解决活动')
    if not stop.get('best_checkpoint'):
        raise NodeError('父停止事件没有选定检查点')
    checkpoint = (_path(parent_root, recovery_result['to_checkpoint']) if recovery else
                  _path(parent_root, stop['best_checkpoint']))
    initial = _path(child_root, child_contract['training']['initial_checkpoint'])
    if not checkpoint.exists() or initial != checkpoint:
        raise NodeError('子节点必须从父停止事件选定的检查点开始')
    evaluations = [r for r in relevant if r['event'] == 'node_evaluated'
                   and r.get('valid') and r['seq'] < stop['seq']
                   and _path(parent_root, r['checkpoint']) == checkpoint]
    if not evaluations and not rollback:
        raise NodeError('父节点选定检查点没有有效评测证据')
    return {'parent_experiment': str(parent_root), 'parent_node_id': parent_id,
             'parent_contract_id': contract['contract_id'], 'contract_path': str(contract_path),
             'stop_seq': stop['seq'], 'advance_seq': advance['seq'] if advance else None,
             'decision_id': advance['decision_id'] if advance else None,
             'checkpoint': str(checkpoint), 'callback': callback,
             'changed_factor': child_contract.get('changed_factor')}


def validate_node_parent(root, row):
    """供账本和状态重放核对节点事件与冻结合同中的外部父关系。"""
    root = Path(root).resolve()
    contract = load_contract(_path(root, row['contract']))
    for key in ('node_id', 'stage', 'contract_id', 'parent_node_id', 'parent_experiment'):
        if row.get(key) != contract.get(key):
            raise NodeError(f'节点字段与冻结合同不一致: {key}')
    if _path(root, row['initial_checkpoint']) != _path(root, contract['training']['initial_checkpoint']):
        raise NodeError('节点初始检查点与冻结合同不一致')
    return validate_external_parent(row['parent_experiment'], child_contract=contract, child_root=root)


def register_node(root, contract_path):
    """显式创建节点；完全相同的重复调用不追加事件。"""
    root = Path(root).resolve()
    contract_path = Path(contract_path).resolve()
    contract = load_contract(contract_path)
    validate_course_training(contract)
    if contract.get('parent_node_id') or contract.get('parent_experiment'):
        if not contract.get('parent_experiment'):
            raise NodeError('外部父节点必须在冻结合同中指定 parent_experiment')
        validate_external_parent(_path(root, contract['parent_experiment']),
                                 child_contract=contract, child_root=root)
    elif contract['stage'] != 'S1-A':
        raise NodeError('只有 S1-A 可在没有外部父节点时创建')
    manifest_path = _path(root, contract['data_manifest'])
    manifest = load_manifest(manifest_path)
    stages = {r['stage'] for r in manifest['episodes']}
    if contract['stage'] not in stages or any(STAGES.index(s) > STAGES.index(contract['stage']) for s in stages):
        raise NodeError('数据清单必须包含当前阶段，且不能包含未来阶段')
    checkpoint = _path(root, contract['training']['initial_checkpoint'])
    if not checkpoint.is_dir():
        raise NodeError('初始检查点目录不存在')
    if (contract['stage'] == 'S1-A' and not contract.get('callback_of')
            and checkpoint != Path(contract['parent']['path']).resolve()):
        raise NodeError('S1-A 初始检查点必须是登记的父模型目录')
    fields = dict(node_id=contract['node_id'], stage=contract['stage'],
                  contract_id=contract['contract_id'], parent_node_id=contract.get('parent_node_id'),
                  contract=str(contract_path), data_manifest=str(manifest_path),
                  initial_checkpoint=str(checkpoint), budget=contract['budget'],
                  best_checkpoint=None, metrics={}, old_group_metrics={}, budget_used={})
    if contract.get('parent_experiment'):
        fields['parent_experiment'] = contract['parent_experiment']
    with Ledger(root) as ledger:
        registrations = ledger.find('experiment_registered')
        nodes = ledger.find('node_created')
        if len(registrations) > 1 or len(nodes) > 1:
            raise NodeError('实验目录只能包含一份合同和一个节点')
        if registrations:
            reg = registrations[0]
            if (reg['contract'] != contract['contract_id']
                    or reg['purpose'] != contract['purpose']
                    or reg.get('node_id') != contract['node_id']
                    or _path(root, reg.get('contract_path', '')) != contract_path):
                raise NodeError('实验目录已绑定不同合同、节点、路径或用途')
        elif ledger.rows:
            raise NodeError('不能接管未登记且非空的账本')
        if nodes:
            if not registrations or any(nodes[0].get(k) != v for k, v in fields.items()):
                raise NodeError('已有节点与冻结合同不一致')
            return {'created': False, 'node': nodes[0]}
        if not registrations:
            ledger.add('experiment_registered', purpose=contract['purpose'],
                       contract=contract['contract_id'], contract_path=str(contract_path),
                       node_id=contract['node_id'])
        node = ledger.add('node_created', **fields)
    return {'created': True, 'node': node}


def main(argv=None):
    parser = argparse.ArgumentParser(description='显式登记单目录课程节点，不启动训练')
    parser.add_argument('action', choices=('register', 'create'))
    parser.add_argument('experiment_dir')
    parser.add_argument('--contract', required=True)
    args = parser.parse_args(argv)
    print(json.dumps(register_node(args.experiment_dir, args.contract),
                     indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
