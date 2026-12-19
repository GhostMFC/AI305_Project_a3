"""通用实验账本：只追加的 JSONL，任何时刻都能从事件重建当前进度。

设计边界：
- 一个实验目录同时只有一个写入者，写锁由操作系统保证。
- 每条事件立即落盘；崩溃只会留下未写完的尾行，恢复时移到旁路文件再截断。
- 中间坏行、跳号、未知事件都不猜，直接标记“待人工复核”。
- 同一件业务事只允许登记一次，重复登记会被拒绝。
"""

from __future__ import annotations

from datetime import datetime
import json
import math
import os
from pathlib import Path

try:
    import fcntl
except ImportError:  # Windows 只做只读查询，写锁需要 Linux/WSL
    fcntl = None

SCHEMA_VERSION = 1

# 每种事件必填字段、业务唯一键、前置事件。
# 前置事件按“共享字段”匹配，例如 branch_result 之前必须有同一 role 的 branch_bound。
EVENT_RULES = {
    'experiment_registered': {
        'required': ('purpose', 'contract'),
        'unique': ('contract',),
    },
    'branch_bound': {
        'required': ('role', 'run_id'),
        'unique': ('role',),
    },
    'branch_result': {
        'required': ('role', 'run_id', 'receipt'),
        'unique': ('role', 'receipt'),
        'requires': ('branch_bound', ('role',)),
    },
    # 逐步执行的最小闭环：先登记尝试，再写帧，再写回执，最后才算完成。
    'attempt_registered': {
        'required': ('attempt_id', 'run_id'),
        'unique': ('attempt_id',),
    },
    'frame_recorded': {
        'required': ('attempt_id', 'step'),
        'unique': ('attempt_id', 'step'),
        'requires': ('attempt_registered', ('attempt_id',)),
    },
    'receipt_written': {
        'required': ('attempt_id', 'receipt'),
        'unique': ('attempt_id',),
        'requires': ('attempt_registered', ('attempt_id',)),
    },
    'attempt_completed': {
        'required': ('attempt_id', 'confirmed_step'),
        'unique': ('attempt_id',),
        'requires': ('receipt_written', ('attempt_id',)),
    },
    'baseline_started': {
        'required': ('exam_id', 'model', 'task', 'profile', 'seeds', 'max_steps'),
        'unique': ('exam_id',),
    },
    'exam_started': {
        'required': ('exam_id', 'model', 'task', 'profile', 'seeds', 'max_steps'),
        'unique': ('exam_id',),
    },
    'seed_completed': {
        'required': ('exam_id', 'seed', 'valid', 'success', 'steps', 'attempt'),
        # repeat 区分同一环境种子的两次有效运行；旧账本没有该字段时按 None 处理。
        'unique': ('exam_id', 'seed', 'repeat', 'attempt'),
        'requires': ('exam_started', ('exam_id',)),
    },
    'exam_completed': {
        'required': ('exam_id', 'summary'),
        'unique': ('exam_id',),
        'requires': ('exam_started', ('exam_id',)),
    },
    'candidate_registered': {
        'required': ('candidate_id', 'parent_id'),
        'unique': ('candidate_id',),
    },
    'training_submitted': {
        'required': ('job_id', 'candidate_id', 'command'),
        'unique': ('job_id',),
    },
    'training_completed': {
        'required': ('job_id', 'checkpoint'),
        'unique': ('job_id',),
        'requires': ('training_submitted', ('job_id',)),
    },
    'course_training_submitted': {
        'required': ('job_id', 'node_id', 'contract_id', 'command', 'pid',
                     'physical_gpus', 'started_at', 'checkpoint_dir'),
        'unique': ('job_id',),
        'requires': ('node_created', ('node_id',)),
    },
    'course_training_completed': {
        'required': ('job_id', 'node_id', 'checkpoint', 'completed_at',
                     'wall_seconds', 'gpu_hours'),
        'unique': ('job_id',),
        'requires': ('course_training_submitted', ('job_id', 'node_id')),
    },
    'course_training_unknown': {
        'required': ('job_id', 'node_id', 'reason', 'checkpoint_complete'),
        'unique': ('job_id',),
        'requires': ('course_training_submitted', ('job_id', 'node_id')),
    },
    'judgement_completed': {
        'required': ('judgement_id', 'parent_exam', 'candidate_exam', 'decision'),
        'unique': ('judgement_id',),
    },
    'takeover_completed': {
        'required': ('takeover_id', 'archive', 'start_step', 'feasible', 'success'),
        'unique': ('takeover_id',),
    },
    'note': {
        'required': ('text',),
        'unique': (),
    },
    'node_created': {'required': ('node_id', 'stage', 'contract_id', 'parent_node_id',
                                  'contract', 'data_manifest', 'initial_checkpoint', 'budget',
                                  'best_checkpoint', 'metrics', 'old_group_metrics',
                                  'budget_used'),
                      'unique': ('node_id',)},
    'node_started': {'required': ('node_id', 'attempt', 'command', 'gpu', 'render', 'started_at', 'pid'),
                      'unique': ('node_id', 'attempt'),
                      'requires': ('node_created', ('node_id',))},
    'node_evaluated': {'required': ('node_id', 'step', 'checkpoint', 'panel', 'attempt',
                                    'metrics', 'old_group_metrics', 'valid'),
                       'unique': ('node_id', 'step', 'checkpoint', 'panel', 'attempt'),
                       'requires': ('node_started', ('node_id', 'attempt'))},
    'node_stopped': {'required': ('node_id', 'attempt', 'reason', 'best_checkpoint',
                                  'decision_id'),
                      'unique': ('node_id', 'attempt'),
                      'requires': ('node_started', ('node_id', 'attempt'))},
    'node_advanced': {'required': ('node_id', 'next_node_id', 'decision_id'),
                      'unique': ('node_id',),
                      'requires': ('node_stopped', ('node_id',))},
    'node_rolled_back': {'required': ('node_id', 'from_checkpoint', 'to_checkpoint',
                                      'replay_ratio', 'decision_id'),
                         'unique': ('node_id', 'decision_id'),
                         'requires': ('node_evaluated', ('node_id',))},
    'node_needs_review': {'required': ('review_id', 'node_id', 'reason', 'evidence'),
                          'unique': ('review_id',),
                          'requires': ('node_created', ('node_id',))},
    'loop_decision': {'required': ('decision_id', 'node_id', 'action', 'evidence', 'contract_check'),
                      'unique': ('decision_id',),
                      'requires': ('node_created', ('node_id',))},
    'teacher_case_registered': {
        'required': ('case_id', 'node_id', 'stage', 'checkpoint', 'case_kind', 'failure_seed'),
        'unique': ('case_id',),
        'requires': ('node_created', ('node_id',)),
    },
    'teacher_diagnosis_authorized': {
        'required': ('authorization_id', 'case_id', 'manager_decision_id'),
        'unique': ('authorization_id',),
        'requires': ('teacher_case_registered', ('case_id',)),
    },
    'teacher_diagnosis_completed': {
        'required': ('diagnosis_id', 'case_id', 'authorization_id', 'valid', 'evidence',
                     'wall_seconds', 'compute_seconds'),
        'unique': ('diagnosis_id',),
        'requires': ('teacher_case_registered', ('case_id',)),
    },
    'teacher_teleop_authorized': {
        'required': ('authorization_id', 'case_id', 'manager_decision_id'),
        'unique': ('authorization_id',),
        'requires': ('teacher_case_registered', ('case_id',)),
    },
    'teacher_teleop_attempted': {
        'required': ('attempt_id', 'case_id', 'authorization_id', 'success',
                     'wall_seconds', 'compute_seconds'),
        'unique': ('attempt_id',),
        'requires': ('teacher_case_registered', ('case_id',)),
    },
    'teacher_teleop_started': {
        'required': ('attempt_id', 'case_id', 'authorization_id'),
        'unique': ('attempt_id',),
        'requires': ('teacher_case_registered', ('case_id',)),
    },
    'recovery_registered': {'required': ('contract_id','receipt'), 'unique': ('contract_id',),
                            'requires': ('experiment_registered', ('contract_id',))},
    'recovery_started': {'required': ('contract_id','node','attempt_id','receipt'),
                         'unique': ('attempt_id',), 'requires': ('recovery_registered', ('contract_id',))},
    'recovery_finished': {'required': ('node','attempt_id','receipt','seconds','ok'),
                          'unique': ('attempt_id',), 'requires': ('recovery_started', ('node','attempt_id'))},
    'expert_recovery_approved': {'required': ('case_id','approval_id','dataset_path','node','attempt_id','candidate'),
                                 'unique': ('approval_id',), 'requires': ('recovery_finished', ('node','attempt_id'))},
    'visual_subagent_dispatched': {'required': ('case_id', 'request_id', 'provider', 'model', 'evidence_steps', 'receipt'),
                                   'unique': ('request_id',)},
    'visual_subagent_response_received': {'required': ('case_id', 'request_id', 'provider', 'model', 'evidence_steps', 'receipt', 'elapsed_seconds'),
                                          'unique': ('request_id',), 'requires': ('visual_subagent_dispatched', ('case_id', 'request_id', 'provider', 'model'))},
    'visual_subagent_diagnosis_verified': {'required': ('case_id', 'request_id', 'provider', 'model', 'evidence_steps', 'receipt', 'elapsed_seconds', 'failure_phase'),
                                           'unique': ('request_id',), 'requires': ('visual_subagent_response_received', ('case_id', 'request_id', 'provider', 'model'))},
    'visual_subagent_host_audited': {'required': ('case_id', 'request_id', 'provider', 'model', 'evidence_steps', 'receipt', 'elapsed_seconds'),
                                     'unique': ('request_id',), 'requires': ('visual_subagent_diagnosis_verified', ('case_id', 'request_id', 'provider', 'model'))},
    'visual_subagent_unavailable': {'required': ('case_id', 'request_id', 'provider', 'model', 'evidence_steps', 'receipt', 'elapsed_seconds', 'reason'),
                                    'unique': ('request_id',)},
    'visual_subagent_rejected': {'required': ('case_id', 'request_id', 'provider', 'model', 'evidence_steps', 'receipt', 'elapsed_seconds', 'reason'),
                                 'unique': ('request_id',), 'requires': ('visual_subagent_dispatched', ('case_id', 'request_id', 'provider', 'model'))},
    'teleop_approved': {
        'required': ('approval_id', 'case_id', 'attempt_id', 'trajectory_a', 'trajectory_b',
                     'program_audit', 'teacher_review', 'teacher_model',
                     'manager_authorization', 'dataset_path', 'host_receipt', 'approval_experiment'),
        'unique': ('approval_id',),
        'requires': ('teacher_case_registered', ('case_id',)),
    },
}

# 允许把产物路径写进事件；写入前必须确认文件存在且在实验目录内。
ARTIFACT_FIELDS = ('artifacts', 'summary', 'receipt', 'checkpoint', 'trajectory_a',
                   'trajectory_b', 'program_audit', 'teacher_review', 'dataset_path')
# 回执和检查点一经写定就不该再变；登记大小与修改时间，重读时核对。
FINGERPRINT_FIELDS = ('receipt', 'checkpoint')


class LedgerError(Exception):
    """账本错误的基类。"""


class LedgerBusy(LedgerError):
    """同一个实验目录已有写入者。"""


class LedgerCorrupt(LedgerError):
    """账本中间损坏，需要人工复核。"""

    def __init__(self, message, *, line=None):
        super().__init__(message)
        self.line = line
        self.needs_review = True


class DuplicateEvent(LedgerError):
    """同一件业务事被重复登记。"""


def _now():
    return datetime.now().astimezone().isoformat(timespec='microseconds')


def _event_name(row):
    return row.get('event')


def _unique_key(row, rule):
    values = []
    for field in rule.get('unique', ()):
        value = row.get(field)
        if field == 'repeat' and value is None:
            value = 1
        if field == 'attempt' and value is None and row.get('event') == 'seed_completed':
            value = 1
        values.append(value)
    return tuple(values)


def _check_artifacts(root, row):
    for field in ARTIFACT_FIELDS:
        value = row.get(field)
        if value is None:
            continue
        values = value if isinstance(value, (list, tuple)) else [value]
        for item in values:
            path = Path(item)
            if not path.is_absolute():
                path = root / path
            path = path.resolve()
            if root != path and root not in path.parents:
                raise LedgerError(f'产物必须在实验目录内: {item}')
            if not path.exists():
                raise LedgerError(f'产物不存在: {item}')


def _validate_row(root, row, *, index=None):
    name = _event_name(row)
    if name not in EVENT_RULES:
        raise LedgerCorrupt(f'未知事件类型: {name!r}', line=index)
    rule = EVENT_RULES[name]
    missing = [field for field in rule['required'] if field not in row]
    if missing:
        raise LedgerError(f'事件 {name} 缺少字段: {missing}')
    _check_artifacts(root, row)
    for filename, expected in row.get('teacher_artifact_snapshot', {}).items():
        path = Path(filename)
        if not path.is_file():
            raise LedgerCorrupt(f'教师批准产物缺失: {filename}', line=index)
        stat = path.stat()
        if [stat.st_size, stat.st_mtime_ns] != expected:
            raise LedgerCorrupt(f'教师批准产物已变化: {filename}', line=index)
    if row.get('event') in ('teleop_approved', 'expert_recovery_approved'):
        dataset = Path(row['dataset_path']).resolve()
        actual = {str(path.resolve()) for path in dataset.rglob('*') if path.is_file()}
        recorded = set(row.get('dataset_files', []))
        if not recorded or actual != recorded:
            raise LedgerCorrupt('批准数据文件集合已改变或缺少冻结记录', line=index)
    for field in FINGERPRINT_FIELDS:
        if field not in row or f'_{field}_size' not in row:
            continue
        path = Path(row[field])
        if not path.is_absolute():
            path = root / path
        stat = path.stat()
        if (stat.st_size, stat.st_mtime_ns) != (row[f'_{field}_size'],
                                                row[f'_{field}_mtime_ns']):
            raise LedgerCorrupt(f'{field} 已被改动，需人工复核: {row[field]}',
                                line=index)


def _record_fingerprints(root, row):
    """登记回执和检查点的大小与修改时间，返回补好字段的新行。"""
    row = dict(row)
    for field in FINGERPRINT_FIELDS:
        if field not in row:
            continue
        path = Path(row[field])
        if not path.is_absolute():
            path = root / path
        stat = path.stat()
        row[f'_{field}_size'] = stat.st_size
        row[f'_{field}_mtime_ns'] = stat.st_mtime_ns
    return row


def _read_rows(root, *, repair=False):
    """读取事件；repair=True 时截掉未提交的尾行（只在持锁恢复时使用）。"""
    path = root / 'events.jsonl'
    if not path.exists():
        return [], False
    rows = []
    tail_partial = False
    with path.open('rb') as stream:
        while True:
            line = stream.readline()
            if not line:
                break
            if not line.endswith(b'\n'):
                tail_partial = True
                if repair:
                    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
                    (root / f'events_partial_{stamp}.json').write_bytes(line)
                    with path.open('r+b') as truncate:
                        truncate.truncate(stream.tell() - len(line))
                        os.fsync(truncate.fileno())
                break
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise LedgerCorrupt(f'第 {len(rows) + 1} 行不是完整 JSON: {error}',
                                    line=len(rows) + 1) from None
            expect_seq = len(rows) + 1
            if row.get('schema_version') != SCHEMA_VERSION:
                raise LedgerCorrupt(f'第 {expect_seq} 行版本不符', line=expect_seq)
            if row.get('seq') != expect_seq:
                raise LedgerCorrupt(f'第 {expect_seq} 行序号为 {row.get("seq")}', line=expect_seq)
            if row.get('experiment_id') != root.name:
                raise LedgerCorrupt(f'第 {expect_seq} 行实验标识不符', line=expect_seq)
            _validate_row(root, row, index=expect_seq)
            rows.append(row)
    return rows, tail_partial


class Ledger:
    """持锁的账本写入器。用 with 或 close() 释放锁。"""

    def __init__(self, root, *, windows_host=False):
        if fcntl is None and (os.name != 'nt' or not windows_host):
            raise LedgerBusy('当前平台没有 fcntl，账本写入请在 WSL/Linux 中运行')
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = (self.root / '.writer.lock').open('a+')
        try:
            if fcntl is None:
                # 宿主视觉专用：锁定同一锁文件的第一个字节，关闭即释放。
                import msvcrt
                self._lock.seek(0)
                msvcrt.locking(self._lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self._lock.close()
            raise LedgerBusy(f'实验目录已有写入者: {self.root}') from None
        try:
            self.rows, self.tail_partial = _read_rows(self.root, repair=True)
            # 重放一遍校验前置关系和重复登记，避免带病继续写。
            self._replay_checks(self.rows)
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if getattr(self, '_lock', None) is not None:
            self._lock.close()
            self._lock = None

    @staticmethod
    def _replay_checks(rows):
        seen = set()
        for index, row in enumerate(rows):
            rule = EVENT_RULES[row['event']]
            key = (row['event'], *_unique_key(row, rule))
            if rule.get('unique') and key in seen:
                raise DuplicateEvent(f'重复事件: {key}')
            seen.add(key)
            if 'requires' in rule:
                needed, fields = rule['requires']
                # 只看当前行之前的事件，保证“前置”确实先发生。
                if not any(other['event'] == needed
                           and all(other.get(f) == row.get(f) for f in fields)
                           for other in rows[:index]):
                    raise LedgerError(f'{row["event"]} 缺少前置事件 {needed}')

    def find(self, event, **fields):
        return [row for row in self.rows if row['event'] == event
                and all(row.get(key) == value for key, value in fields.items())]

    def add(self, event, *, diagnosis_service=None, diagnosis_archive=None,
            diagnosis_proposal=None, **fields):
        row = {'schema_version': SCHEMA_VERSION, 'seq': len(self.rows) + 1,
               'time': _now(), 'experiment_id': self.root.name, 'event': event, **fields}
        if event not in EVENT_RULES:
            raise LedgerError(f'未知事件类型: {event}')
        if (event == 'node_rolled_back' or
                event == 'loop_decision' and row.get('action') in ('rollback', 'confirmation_callback')):
            # 仅写入时重算证据；读历史账本不递归触发决策。
            from .course_node import validate_recovery_event
            validate_recovery_event(self.root, self.rows, row)
        rule = EVENT_RULES[event]
        missing = [field for field in rule['required'] if field not in row]
        if missing:
            raise LedgerError(f'事件 {event} 缺少字段: {missing}')
        key = (event, *_unique_key(row, rule))
        if rule.get('unique'):
            for old in self.rows:
                old_rule = EVENT_RULES[old['event']]
                if (old['event'], *_unique_key(old, old_rule)) == key:
                    raise DuplicateEvent(f'重复事件: {key}')
        if 'requires' in rule:
            needed, fields = rule['requires']
            if not any(other['event'] == needed
                       and all(other.get(f) == row.get(f) for f in fields)
                       for other in self.rows):
                raise LedgerError(f'{event} 缺少前置事件 {needed}')
        if event == 'node_created':
            stage_order = ('S1-A', 'S1-B', 'S2', 'S3', 'S4')
            if row['stage'] not in stage_order:
                raise LedgerError(f'课程阶段不合法: {row["stage"]}')
            parent_id = row.get('parent_node_id')
            if row.get('parent_experiment'):
                from .course_node import validate_node_parent
                validate_node_parent(self.root, row)
                registrations = self.find('experiment_registered')
                if (len(registrations) != 1 or self.find('node_created')
                        or registrations[0].get('contract') != row['contract_id']
                        or registrations[0].get('node_id') != row['node_id']):
                    raise LedgerError('外部父节点模式要求单目录单节点合同登记')
            elif parent_id is not None:
                parent = next((old for old in reversed(self.rows)
                               if old['event'] == 'node_created'
                               and old.get('node_id') == parent_id), None)
                if parent is None:
                    raise LedgerError(f'父节点不存在: {parent_id}')
                if stage_order.index(row['stage']) != stage_order.index(parent['stage']) + 1:
                    raise LedgerError('子节点阶段必须紧接父节点阶段')
                if not any(old['event'] == 'node_advanced'
                           and old.get('node_id') == parent_id
                           and old.get('next_node_id') == row['node_id']
                           for old in self.rows):
                    raise LedgerError('父节点没有明确推进事件，不得创建后续节点')
        if event == 'node_started' and row.get('job_id') is not None:
            if not any(old['event'] == 'course_training_submitted'
                       and old.get('job_id') == row['job_id']
                       and old.get('node_id') == row['node_id'] for old in self.rows):
                raise LedgerError('课程 node_started 缺少 course_training_submitted')
        if event == 'node_evaluated':
            attempt_exists = any(old['event'] == 'node_started'
                                 and old.get('node_id') == row['node_id']
                                 and old.get('attempt') == row['attempt']
                                 for old in self.rows)
            if not attempt_exists:
                raise LedgerError('node_evaluated 缺少同一 attempt 的 node_started')
        if event == 'node_advanced':
            if row.get('next_experiment'):
                target = Path(row['next_experiment'])
                if not target.is_absolute() or target.resolve() == self.root:
                    raise LedgerError('外部推进目标必须是不同实验目录的绝对路径')
            source = next((old for old in self.rows if old['event'] == 'node_created'
                           and old.get('node_id') == row['node_id']), None)
            order = ('S1-A', 'S1-B', 'S2', 'S3', 'S4')
            if source is None:
                raise LedgerError('node_advanced 缺少源节点')
            if source.get('stage') not in order or order.index(source['stage']) >= len(order) - 1:
                raise LedgerError('该课程阶段没有合法的下一阶段')
            stopped = any(old['event'] == 'node_stopped'
                          and old.get('node_id') == row['node_id'] for old in self.rows)
            if not stopped:
                raise LedgerError('node_advanced 缺少 node_stopped')
        if event == 'experiment_registered':
            existing = next((old for old in self.rows
                             if old['event'] == 'experiment_registered'), None)
            if existing is not None and (existing.get('contract') != row.get('contract')
                                         or existing.get('purpose') != row.get('purpose')):
                raise LedgerError('实验目录已绑定不同合同或用途')
        if event in ('teacher_diagnosis_authorized', 'teacher_teleop_authorized'):
            from .teacher_case import _check_budget
            _check_budget(self, row['case_id'], 'diagnoses_remaining' if
                          event == 'teacher_diagnosis_authorized' else 'attempts_remaining')
            if event == 'teacher_teleop_authorized':
                _check_budget(self, row['case_id'], 'successful_teleops_remaining')
            action = ('authorize_diagnosis' if event == 'teacher_diagnosis_authorized'
                      else 'authorize_teleop')
            case = next((old for old in self.rows
                         if old['event'] == 'teacher_case_registered'
                         and old.get('case_id') == row['case_id']), None)
            decision = next((old for old in self.rows
                             if old['event'] == 'loop_decision'
                             and old.get('decision_id') == row['manager_decision_id']), None)
            if not (case and decision and decision.get('node_id') == case.get('node_id')
                    and decision.get('action') == action and decision.get('contract_check') is True
                    and isinstance(decision.get('evidence'), dict)
                    and decision['evidence'].get('case_id') == row['case_id']):
                raise LedgerError(f'{event} 缺少匹配的 manager {action} 决策')
        if event == 'teacher_case_registered':
            node = self.find('node_created', node_id=row['node_id'])
            if len(node) != 1 or node[0]['stage'] != row['stage']:
                raise LedgerError('案件阶段必须与实际节点相同')
            if row['case_kind'] not in ('formal_failure', 'historical', 'pilot', 'development'):
                raise LedgerError('未知案件用途')
            if type(row['failure_seed']) is not int or row['failure_seed'] < 0:
                raise LedgerError('案件种子必须是非负整数')
            if row['case_kind'] == 'formal_failure' and not 24000 <= row['failure_seed'] <= 24999:
                raise LedgerError('正式失败池仅允许24000..24999')
        if event == 'teacher_diagnosis_completed':
            if type(row['valid']) is not bool:
                raise LedgerError('valid 必须为布尔值')
            if row['valid']:
                from .archive_service import ArchiveService
                if not isinstance(diagnosis_service, ArchiveService):
                    raise LedgerError('有效诊断必须由当前档案服务重新核验')
                checked, _ = diagnosis_service.op_diagnosis_check(
                    diagnosis_archive, diagnosis_proposal)
                if (checked != row['evidence'] or checked.get('binding_complete') is not True
                        or checked.get('reference_check') != 'passed'
                        or checked.get('assessment') == 'insufficient_evidence'):
                    raise LedgerError('诊断结论与当前服务证据不一致或未通过')
                cases = self.find('teacher_case_registered', case_id=row['case_id'])
                if len(cases) != 1 or cases[0].get('archive_case') != checked.get('case'):
                    raise LedgerError('当前诊断服务案件与登记案件不一致')
            from .teacher_case import _check_budget
            _check_budget(self, row['case_id'], 'diagnoses_remaining', consume=row['valid'] is True)
            auth = next((old for old in self.rows
                         if old['event'] == 'teacher_diagnosis_authorized'
                         and old.get('authorization_id') == row['authorization_id']
                         and old.get('case_id') == row['case_id']), None)
            if auth is None:
                raise LedgerError('诊断完成缺少本案件诊断授权')
            if row['valid'] and not (isinstance(row['evidence'], dict)
                                     and row['evidence'].get('binding_complete') is True
                                     and row['evidence'].get('reference_check') == 'passed'):
                raise LedgerError('有效诊断必须来自完整案件绑定和实际引用核验')
        if event in ('teacher_teleop_started', 'teacher_teleop_attempted'):
            auth = next((old for old in self.rows
                         if old['event'] == 'teacher_teleop_authorized'
                         and old.get('authorization_id') == row['authorization_id']
                         and old.get('case_id') == row['case_id']), None)
            if auth is None:
                raise LedgerError('遥操尝试缺少本案件遥操授权')
            if event == 'teacher_teleop_started':
                from .teacher_case import _check_budget
                _check_budget(self, row['case_id'], 'attempts_remaining')
                _check_budget(self, row['case_id'], 'successful_teleops_remaining')
            else:
                if type(row['success']) is not bool:
                    raise LedgerError('success 必须为布尔值')
                if not self.find('teacher_teleop_started', attempt_id=row['attempt_id'],
                                 case_id=row['case_id'], authorization_id=row['authorization_id']):
                    raise LedgerError('遥操完成必须先登记同案件同授权的实际尝试')
        if event in ('teacher_diagnosis_completed', 'teacher_teleop_attempted'):
            for cost in ('wall_seconds', 'compute_seconds'):
                value = row[cost]
                if (isinstance(value, bool) or not isinstance(value, (int, float))
                        or not math.isfinite(value) or value < 0):
                    raise LedgerError(f'{cost} 必须是有限非负数')
        if event == 'recovery_started':
            from .recovery import status
            current = status(self.root, self.rows)
            if (current['next'] != row['node'] or self.root.name != row['contract_id'] or
                    self.find('recovery_started', node=row['node'])):
                raise LedgerError('纠正节点不在当前前沿或已经启动')
            if row['node'].endswith('/vision'):
                remaining = current['limits']['requests'] - current['requests']
                if not 1 <= row['requests'] <= min(2, remaining):
                    raise LedgerError('视觉额度错误')
            elif row['requests'] != 0:
                raise LedgerError('非视觉节点不可申请模型调用')
        if event == 'expert_recovery_approved':
            from .recovery_review import authorize
            authorize(self, row)
        if event == 'teleop_approved':
            from .teacher_case import validate_approval_artifacts, _check_budget
            if Path(row['approval_experiment']).resolve() != self.root:
                raise LedgerError('批准实验身份不匹配')
            _check_budget(self, row['case_id'], 'successful_teleops_remaining')
            if self.find('teleop_approved', attempt_id=row['attempt_id']):
                raise LedgerError('同一实际双轨尝试不能重复批准')
            validate_approval_artifacts(row)
            case = next((old for old in self.rows
                         if old['event'] == 'teacher_case_registered'
                         and old.get('case_id') == row['case_id']), None)
            attempt = next((old for old in self.rows
                            if old['event'] == 'teacher_teleop_attempted'
                            and old.get('attempt_id') == row['attempt_id']
                            and old.get('case_id') == row['case_id']), None)
            auth = next((old for old in self.rows
                         if old['event'] == 'teacher_teleop_authorized'
                         and old.get('authorization_id') == row['manager_authorization']
                         and old.get('case_id') == row['case_id']), None)
            if case is None or attempt is None or attempt.get('success') is not True or auth is None:
                raise LedgerError('teleop_approved 必须绑定成功实际尝试和 manager 遥操授权')
            if attempt['authorization_id'] != row['manager_authorization']:
                raise LedgerError('批准授权必须与实际尝试授权相同')
            if row.get('teacher_model') != 'GPT-6.3 Astra':
                raise LedgerError('teleop_approved 必须绑定 GPT-6.3 Astra 实际审查')
            if case.get('case_kind') != 'formal_failure' or not 24000 <= int(case['failure_seed']) <= 24999:
                raise LedgerError('正式纠正数据仅允许 failure pool 24000..24999')
            paths = [Path(row[key]).resolve() for key in
                     ('trajectory_a', 'trajectory_b', 'program_audit', 'teacher_review', 'host_receipt')]
            dataset = Path(row['dataset_path']).resolve()
            if not dataset.is_dir():
                raise LedgerError('批准数据必须为目录')
            paths.extend(path for path in dataset.rglob('*') if path.is_file())
            if len(paths) == 5:
                raise LedgerError('批准数据目录不能为空')
            row['teacher_artifact_snapshot'] = {
                str(path): [path.stat().st_size, path.stat().st_mtime_ns] for path in paths}
            row['dataset_files'] = sorted(str(path.resolve()) for path in dataset.rglob('*')
                                          if path.is_file())
        if (event == 'node_created' and row.get('parent_node_id') is not None
                and not row.get('parent_experiment')):
            parent_id = row['parent_node_id']
            if not any(old['event'] == 'node_advanced'
                       and old.get('node_id') == parent_id
                       and old.get('next_node_id') == row['node_id']
                       for old in self.rows):
                raise LedgerError('父节点没有明确推进到该子节点')
        _check_artifacts(self.root, row)
        row = _record_fingerprints(self.root, row)
        path = self.root / 'events.jsonl'
        with path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        self.rows.append(row)
        return row

    def state(self):
        """按顺序重放事件，得到“现在做到哪了”。"""
        state = {'experiment_id': self.root.name, 'events': len(self.rows),
            'exams': {}, 'training': {}, 'candidates': {}, 'judgements': {},
                  'takeovers': {}, 'branches': {}, 'notes': [], 'nodes': {}, 'decisions': [],
                  'frontier': [], 'needs_review': []}
        for row in self.rows:
            event = row['event']
            if event in ('exam_started', 'baseline_started'):
                state['exams'][row['exam_id']] = {
                    'model': row['model'], 'task': row['task'], 'profile': row['profile'],
                    'max_steps': row['max_steps'], 'seeds': list(row['seeds']),
                    'completed': {}, 'summary': None, 'started_at': row['time']}
            elif event == 'seed_completed':
                exam = state['exams'].setdefault(row['exam_id'], {'completed': {}})
                # 保留历史兼容映射；完整重复记录另存 runs。
                exam.setdefault('completed', {})[int(row['seed'])] = row
                exam.setdefault('runs', []).append(row)
            elif event == 'exam_completed':
                state['exams'].setdefault(row['exam_id'], {})['summary'] = row['summary']
            elif event == 'candidate_registered':
                state['candidates'][row['candidate_id']] = row
            elif event == 'training_submitted':
                state['training'][row['job_id']] = {**row, 'status': 'submitted'}
            elif event == 'course_training_submitted':
                state['training'][row['job_id']] = {**row, 'status': 'submitted'}
            elif event == 'course_training_unknown':
                state['training'].setdefault(row['job_id'], {}).update(row, status='stopped_unknown')
            elif event == 'course_training_completed':
                state['training'].setdefault(row['job_id'], {}).update(row, status='completed')
            elif event == 'training_completed':
                job = state['training'].setdefault(row['job_id'], {})
                job.update(row)
                job['status'] = 'completed'
            elif event == 'judgement_completed':
                state['judgements'][row['judgement_id']] = row
            elif event == 'takeover_completed':
                state['takeovers'][row['takeover_id']] = row
            elif event == 'branch_bound':
                state['branches'][row['run_id']] = {'role': row['role'], 'result': None}
            elif event == 'branch_result':
                state['branches'].setdefault(row['run_id'], {})['result'] = row
            elif event == 'note':
                state['notes'].append(row['text'])
            elif event == 'node_created':
                state['nodes'][row['node_id']] = {'created': row, 'attempts': [],
                                                  'evaluations': [], 'status': 'created',
                                                  'parent_node_id': row.get('parent_node_id'),
                                                  'stage': row.get('stage'),
                                                  'contract_id': row.get('contract_id'),
                                                  'latest_checkpoint': None,
                                                  'best_checkpoint': row.get('best_checkpoint'),
                                                  'metrics': row.get('metrics', {}),
                                                  'old_group_metrics': row.get('old_group_metrics', {}),
                                                  'budget': row.get('budget'),
                                                  'budget_used': row.get('budget_used')}
            elif event == 'node_advanced':
                source = state['nodes'].setdefault(row['node_id'], {})
                source['node_advanced'] = row
                source.setdefault('children', []).append(row['next_node_id'])
                state['nodes'].setdefault(row['next_node_id'], {})['parent_node_id'] = row['node_id']
            elif event == 'node_started':
                node = state['nodes'].setdefault(row['node_id'], {'attempts': [], 'evaluations': []})
                node['attempts'].append(row)
                node['status'] = 'running'
                node['active_attempt'] = row.get('attempt')
            elif event == 'node_evaluated':
                node = state['nodes'].setdefault(row['node_id'], {'attempts': [], 'evaluations': []})
                node['evaluations'].append(row)
                node['latest_checkpoint'] = row.get('checkpoint')
                if row.get('valid'):
                    node['metrics'] = row.get('metrics', {})
                    node['old_group_metrics'] = row.get('old_group_metrics', {})
            elif event == 'node_stopped':
                state['nodes'].setdefault(row['node_id'], {})['stop'] = row
                state['nodes'][row['node_id']]['status'] = 'stopped'
                state['nodes'][row['node_id']]['best_checkpoint'] = row.get('best_checkpoint')
            elif event in ('node_rolled_back', 'node_needs_review'):
                state['nodes'].setdefault(row['node_id'], {})[event] = row
            elif event == 'loop_decision':
                state['decisions'].append(row)
            elif event.startswith('teacher_') or event == 'teleop_approved':
                state.setdefault('teacher_events', []).append(row)
            elif event.startswith('visual_subagent_'):
                state.setdefault('visual_subagent', {}).setdefault(row['request_id'], []).append(row)
        stage_order = ('S1-A', 'S1-B', 'S2', 'S3', 'S4')
        advanced = {row.get('node_id') for row in self.rows
                    if row['event'] == 'node_advanced'}
        for node_id, node in state['nodes'].items():
            if node.get('status') not in ('created', 'stopped_unknown') or node_id in advanced:
                continue
            created = node['created']
            stage = created.get('stage')
            previous = [item for item in state['nodes'].values()
                        if item.get('created', {}).get('stage') in stage_order
                        and stage in stage_order
                        and stage_order.index(item['created']['stage']) < stage_order.index(stage)]
            if all(item.get('status') == 'stopped'
                   and item.get('node_advanced') for item in previous):
                state['frontier'].append(node_id)
        for node_id, node in state['nodes'].items():
            node.setdefault('children', [])
            if node.get('status') == 'stopped' and not node.get('node_advanced'):
                state['needs_review'].append(node_id)
        return state


def read_ledger(root):
    """只读查询；不修盘。尾行未提交时通过 tail_partial 返回给调用者。"""
    root = Path(root).resolve()
    rows, tail_partial = _read_rows(root, repair=False)
    Ledger._replay_checks(rows)
    return rows, {'tail_partial': tail_partial, 'events': len(rows)}
