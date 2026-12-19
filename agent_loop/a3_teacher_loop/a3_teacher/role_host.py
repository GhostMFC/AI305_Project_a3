"""可信本地配置绑定角色；模型只能调用显式 handlers。"""
from __future__ import annotations

from copy import deepcopy
from functools import partial
from datetime import datetime, timezone
import inspect
import json
from pathlib import Path

from . import loop, training_job
from .ledger import Ledger, read_ledger
from .role_access import RoleAccess, RoleAccessError


def verify_model_receipt(path, *, receipt_root, case_id, session_id, call_id, review):
    """receipt_root 必须来自宿主；不接受 proposal 指定的信任根。"""
    path, root = Path(path).resolve(), Path(receipt_root).resolve()
    if path.parent != root or path.name != f'{call_id}.json':
        raise RoleAccessError('回执不在受信宿主目录')
    receipt = json.loads(path.read_text(encoding='utf-8'))
    expected = {'role': 'teacher', 'provider': 'yundou-gpt', 'actual_model': 'gpt-6.3-astra',
                'case_id': case_id, 'session_id': session_id, 'call_id': call_id}
    if any(receipt.get(key) != value for key, value in expected.items()) or not receipt.get('time'):
        raise RoleAccessError('回执身份不符')
    try:
        content = receipt['structured_result'][0]['message']['content']
        actual_review = json.loads(content)
    except (KeyError, IndexError, TypeError, ValueError) as error:
        raise RoleAccessError('回执无结构化审查 JSON') from error
    if actual_review != review:
        raise RoleAccessError('teacher review 与真实响应不一致')
    return receipt


class Host:
    def __init__(self, config):
        if isinstance(config, (str, Path)):
            config = json.loads(Path(config).read_text(encoding='utf-8'))
        self.config = deepcopy(config)
        config = self.config
        if config.get('memory_root'):
            from .memory_store import build_memory_allowlists
            memory = build_memory_allowlists(
                config['memory_root'], teacher_proposals=config.get('teacher_proposals', ()),
                legacy_teacher_files=config.get('legacy_teacher_files', ()),
                teacher_case_files=config.get('teacher_case_files', ()))
            manager = config['access']['role'] == 'manager'
            config['access']['memory_files'] = list(memory.manager_files if manager else memory.teacher_files)
            if not manager:
                config['access']['proposal_root'] = memory.teacher_proposal_root
        self.access = RoleAccess(**config['access'])
        self.archive_root = Path(config['archive_root']).resolve()
        self.output_root = Path(config['output_root']).resolve()
        # 只给 Adapter 本案映射，不传其他案件。
        self.cases = {}
        if self.access.role == 'teacher':
            binding = config.get('cases', {}).get(self.access.archive)
            if not isinstance(binding, dict) or binding.get('case_id') != self.access.case_id:
                raise RoleAccessError('cases 缺少当前案件的精确档案绑定')
            self.cases = {self.access.archive: {key: deepcopy(value) for key, value in binding.items()
                          if key in ('archive_id', 'checkpoint', 'task', 'seed', 'repeat', 'attempt')}}
        self.teleop = None
        self.receipt_root = Path(config.get('receipt_root',
                                self.access.experiment_root / 'model_calls')).resolve()
        proposal = self.access.proposal_root
        if proposal and (self.receipt_root.is_relative_to(proposal)
                         or proposal.is_relative_to(self.receipt_root)):
            raise RoleAccessError('模型回执目录不得与 proposal 目录重叠')
        if self.access.teleop_pair_ids:
            self._load_teleop()
        self.handlers = ({'status': self.status, 'decide': self.decide, 'read_file': self.read_file}
                         if self.access.role == 'manager' else
                          {'read_file': self.read_file, 'write_proposal': self.write_proposal})
        if self.access.role == 'manager' and config.get('allow_training_submit') is True:
            self.handlers['submit'] = self.submit
        if self.access.role == 'manager':
            from .role_authorization import authorize_diagnosis, authorize_teleop
            self.handlers.update(authorize_diagnosis=partial(authorize_diagnosis, self),
                                 authorize_teleop=partial(authorize_teleop, self))
            if config.get('recovery_targets'):
                self.handlers['authorize_recovery'] = self.authorize_recovery
            if config.get('memory_root'):
                self.handlers['publish_memory_status'] = self.publish_memory_status
                self.handlers['merge_memory_proposal'] = self.merge_memory_proposal

    def _load_teleop(self):
        from .teleop import TeleopService
        rows, state = read_ledger(self.access.experiment_root)
        if state.get('tail_partial'):
            raise RoleAccessError('授权账本尾行不完整')
        for pair in self.access.teleop_pair_ids:
            approval = self.config.get('approved_pairs', {}).get(pair)
            if not isinstance(approval, dict) or approval.get('case_id') != self.access.case_id:
                raise RoleAccessError('pair 无本案宿主授权')
            if not any(row.get('event') == 'teacher_teleop_authorized'
                       and row.get('case_id') == self.access.case_id
                       and row.get('authorization_id') == approval.get('authorization_id')
                       for row in rows):
                raise RoleAccessError('pair 缺少账本遥操授权')
            if not (self.output_root / pair).resolve().is_relative_to(self.output_root):
                raise RoleAccessError('pair 路径越界')
        self.teleop = TeleopService(self.archive_root, self.output_root, cases=self.cases)
        if not hasattr(self.teleop, 'load_pair'):
            raise RoleAccessError('TeleopService 尚未提供只读 load_pair，拒绝新建替代')
        for pair in self.access.teleop_pair_ids:
            self.teleop.load_pair(pair)

    def status_provider(self):
        return loop.build_status(self.access.experiment_root, contract_id=self.access.contract_id)

    def status(self):
        self.access.authorize_tool('status', {})
        with Ledger(self.access.experiment_root):
            status = self.status_provider()
            self.access.record_status(seq=status['status_seq'], node_id=status['node_id'],
                                      contract_id=status['contract_id'], status=status)
        return dict(status, session_id=self.access.session_id)

    def _identity(self, session_id, seq, node_id, contract_id):
        return dict(session_id=session_id, seq=seq, node_id=node_id, contract_id=contract_id)

    def decide(self, *, session_id, seq, node_id, contract_id, action, decision_id,
               training_overrides=None):
        self.access.authorize_tool('decide', {})
        with Ledger(self.access.experiment_root) as ledger:
            status = self.status_provider()
            self.access.require_submission(self._identity(session_id, seq, node_id, contract_id), status)
            # 不接受模型传入面板；只用受信证据重建接口。
            payload = loop.decide(self.access.experiment_root, action=action,
                                  decision_id=decision_id, status_seq=seq,
                                  contract_id=contract_id, training_overrides=training_overrides)
            return ledger.add('loop_decision', **payload)

    def submit(self, *, session_id, seq, node_id, contract_id, decision_id=None):
        self.access.authorize_tool('submit', {})
        if self.config.get('allow_training_submit') is not True:
            raise RoleAccessError('宿主未授权本会话启动训练')
        # training_job 自己持锁；必须在其事务内调用身份检查，不能先检查再启动。
        if 'role_guard' not in inspect.signature(training_job.submit).parameters:
            raise RoleAccessError('training_job 缺少锁内 role_guard，拒绝训练启动')
        identity = self._identity(session_id, seq, node_id, contract_id)

        def guard():
            status = self.status_provider()
            self.access.require_submission(identity, status)
            if status.get('blockers'):
                raise RoleAccessError('课程状态有 blocker')
            if node_id not in status.get('frontier', []) and not decision_id:
                raise RoleAccessError('非 frontier 节点必须有继续决策')

        training = self.config.get('training', {})
        allowed = {'contract_path', 'cwd', 'physical_gpus'}
        if set(training) != allowed:
            raise RoleAccessError('training 配置必须只含 contract_path/cwd/physical_gpus')
        return training_job.submit(self.access.experiment_root, node_id=self.access.node_id,
                                   decision_id=decision_id, role_guard=guard, **training)

    def read_file(self, path):
        self.access.authorize_tool('read_file', {'path': path})
        return {'text': self.access.read_file(path)}

    def authorize_recovery(self, *, session_id, seq, node_id, contract_id,
                           action, decision_id, target_id):
        self.access.authorize_tool('authorize_recovery', {})
        target = self.config.get('recovery_targets', {}).get(target_id)
        if not isinstance(target, dict) or set(target) != {'contract_path', 'experiment_root'}:
            raise RoleAccessError('恢复目标必须由宿主预先冻结')
        identity = self._identity(session_id, seq, node_id, contract_id)

        def guard():
            self.access.require_submission(identity, self.status_provider())

        return loop.authorize_recovery(
            self.access.experiment_root, action=action, decision_id=decision_id,
            status_seq=seq, contract_id=contract_id,
            child_contract_path=target['contract_path'], next_experiment=target['experiment_root'],
            role_guard=guard)

    def publish_memory_status(self, *, session_id, seq, node_id, contract_id):
        self.access.authorize_tool('publish_memory_status', {})
        from .memory_store import update_node_status
        with Ledger(self.access.experiment_root):
            status = self.status_provider()
            self.access.require_submission(self._identity(session_id, seq, node_id, contract_id), status)
            path = update_node_status(self.config['memory_root'], status,
                                      source=f'loop.status:{self.access.experiment_root}')
        return {'path': str(path)}

    def merge_memory_proposal(self, *, session_id, seq, node_id, contract_id, proposal_id):
        self.access.authorize_tool('merge_memory_proposal', {})
        target = self.config.get('memory_merges', {}).get(proposal_id)
        if not isinstance(target, dict) or set(target) != {'proposal', 'destination'}:
            raise RoleAccessError('记忆合并目标必须由宿主预先授权')
        from .memory_store import merge_teacher_proposal
        with Ledger(self.access.experiment_root):
            self.access.require_submission(self._identity(session_id, seq, node_id, contract_id),
                                           self.status_provider())
            path = merge_teacher_proposal(self.config['memory_root'], target['proposal'],
                                           destination=target['destination'], source=self.access.session_id)
        return {'path': str(path)}

    def write_proposal(self, name, text, training_suggestion=None):
        self.access.authorize_tool('write_proposal', {'name': name})
        if training_suggestion is not None:
            from .course_decision import training_adjustments
            # 绑定宿主案件，不把专家提案写入决策账本。
            proposal = dict(case_id=self.access.case_id, node_id=self.access.node_id,
                            contract_id=self.access.contract_id, text=text,
                            training_suggestion=training_adjustments(training_suggestion))
            text = json.dumps(proposal, ensure_ascii=False, allow_nan=False)
        return {'path': str(self.access.write_proposal(name, text))}

    def record_model_response(self, response):
        """仅真实客户端响应调用；不注册为模型工具。"""
        call_id = response.get('id')
        if (not isinstance(call_id, str) or not call_id
                or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in call_id)):
            raise RoleAccessError('模型响应缺少安全 call id')
        if response.get('model') != self.access.model:
            raise RoleAccessError('真实响应模型与固定路由不符，禁止 fallback')
        result = response.get('choices')
        if not isinstance(result, list) or not result:
            raise RoleAccessError('模型响应缺少 choices')
        receipt = {'role': self.access.role, 'provider': self.access.provider,
                   'actual_model': response['model'], 'session_id': self.access.session_id,
                   'case_id': self.access.case_id, 'call_id': call_id,
                   'time': datetime.now(timezone.utc).isoformat(), 'structured_result': result}
        self.receipt_root.mkdir(parents=True, exist_ok=True)
        path = self.receipt_root / (call_id + '.json')
        with path.open('x', encoding='utf-8') as stream:
            json.dump(receipt, stream, ensure_ascii=False, allow_nan=False)
        return path
