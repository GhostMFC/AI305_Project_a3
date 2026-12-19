"""教师案件预算、授权分离、幂等与双轨批准。"""

import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
from types import SimpleNamespace

from a3_teacher.ledger import Ledger, LedgerError
from a3_teacher.teacher_case import (TeacherCaseError, approve_teleop, authorize_diagnosis,
                                     authorize_teleop, record_diagnosis,
                                     record_teleop_attempt, register_case, stage_budget)
from a3_teacher.teacher_case import start_teleop_attempt
from a3_teacher.teacher_case import validate_export


class TeacherCaseTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name) / 'exp'
        self.root.mkdir()
        self.checkpoint = self.root / 'checkpoint'
        self.checkpoint.mkdir()
        self._create_node(self.root, 'n1', 'S4')

    def tearDown(self):
        self.temp.cleanup()

    def _create_node(self, root, node_id, stage, parent_experiment=None):
        fake_fcntl = SimpleNamespace(LOCK_EX=1, LOCK_NB=2, flock=lambda *args: None)
        with mock.patch('a3_teacher.ledger.fcntl', fake_fcntl):
            with Ledger(root) as ledger:
                ledger.add('experiment_registered', purpose='test', contract='c1',
                           contract_path=str(root / 'contract.json'))
                fields = dict(node_id=node_id, stage=stage, contract_id='c1',
                              parent_node_id=None, contract='contract.json',
                              data_manifest='manifest.json', initial_checkpoint='checkpoint',
                              best_checkpoint=None, metrics={}, old_group_metrics={},
                              budget={'wall_hours': 8}, budget_used={})
                if parent_experiment is not None:
                    fields['parent_experiment'] = str(parent_experiment)
                (root / 'contract.json').write_text(json.dumps({
                    **{key: fields.get(key) for key in ('node_id', 'stage', 'contract_id',
                                                       'parent_node_id', 'parent_experiment')},
                    'training': {'initial_checkpoint': 'checkpoint', 'lr': 0.1}}), encoding='utf-8')
                with mock.patch('a3_teacher.course_node.validate_node_parent', return_value={}):
                    ledger.add('node_created', **fields)

    def _manager(self, action, decision_id, case_id='case1'):
        fake_fcntl = SimpleNamespace(LOCK_EX=1, LOCK_NB=2, flock=lambda *args: None)
        with mock.patch('a3_teacher.ledger.fcntl', fake_fcntl):
            with Ledger(self.root) as ledger:
                ledger.add('loop_decision', decision_id=decision_id, node_id='n1', action=action,
                           evidence={'case_id': case_id}, contract_check=True)

    def _call(self, fn, *args, **kwargs):
        fake_fcntl = SimpleNamespace(LOCK_EX=1, LOCK_NB=2, flock=lambda *args: None)
        with mock.patch('a3_teacher.ledger.fcntl', fake_fcntl):
            return fn(*args, **kwargs)

    def test_diagnosis_and_teleop_authorization_are_separate(self):
        self._call(register_case, self.root, case_id='case1', checkpoint=self.checkpoint,
                   case_kind='formal_failure', failure_seed=24001)
        self._manager('authorize_diagnosis', 'd1')
        self._call(authorize_diagnosis, self.root, case_id='case1', authorization_id='da1',
                   manager_decision_id='d1')
        with self.assertRaises(LedgerError):
            self._call(record_teleop_attempt, self.root, attempt_id='t1', case_id='case1',
                       authorization_id='da1', success=False, wall_seconds=2, compute_seconds=3)

        self._manager('authorize_teleop', 't1-decision')
        self._call(authorize_teleop, self.root, case_id='case1', authorization_id='ta1',
                   manager_decision_id='t1-decision')
        self._call(start_teleop_attempt, self.root, attempt_id='try1', case_id='case1',
                   authorization_id='ta1')
        row = self._call(record_teleop_attempt, self.root, attempt_id='try1', case_id='case1',
                         authorization_id='ta1', success=False, wall_seconds=7,
                         compute_seconds=11)
        self.assertFalse(row['success'])
        budget = stage_budget(self.root, 'S4')
        self.assertEqual(budget['total_attempts'], 1)
        self.assertEqual(budget['wall_seconds'], 7)
        self.assertEqual(budget['compute_seconds'], 11)

    def test_valid_diagnosis_requires_verified_service_evidence_and_is_idempotent(self):
        self._call(register_case, self.root, case_id='case1', checkpoint=self.checkpoint,
                   case_kind='formal_failure', failure_seed=24002)
        self._manager('authorize_diagnosis', 'd1')
        self._call(authorize_diagnosis, self.root, case_id='case1', authorization_id='da1',
                   manager_decision_id='d1')
        with self.assertRaises(TeacherCaseError):
            self._call(record_diagnosis, self.root, diagnosis_id='diag1', case_id='case1',
                       authorization_id='da1', valid=True,
                       evidence={'binding_complete': True, 'reference_check': 'unverified'})
        evidence = {'binding_complete': True, 'reference_check': 'verified'}
        first = self._call(record_diagnosis, self.root, diagnosis_id='diag1', case_id='case1',
                           authorization_id='da1', valid=False, evidence=evidence)
        second = self._call(record_diagnosis, self.root, diagnosis_id='diag1', case_id='case1',
                            authorization_id='da1', valid=False, evidence=evidence)
        self.assertEqual(first['seq'], second['seq'])
        self.assertEqual(stage_budget(self.root, 'S4')['valid_diagnoses'], 0)

    def test_approval_requires_two_tracks_program_audit_teacher_review_and_manager_auth(self):
        self._call(register_case, self.root, case_id='case1', checkpoint=self.checkpoint,
                   case_kind='formal_failure', failure_seed=24999)
        self._manager('authorize_teleop', 't1-decision')
        self._call(authorize_teleop, self.root, case_id='case1', authorization_id='ta1',
                   manager_decision_id='t1-decision')
        self._call(start_teleop_attempt, self.root, attempt_id='try1', case_id='case1',
                   authorization_id='ta1')
        traj_a = self.root / 'a.json'
        traj_b = self.root / 'b.json'
        dataset = self.root / 'correction'
        dataset.mkdir()
        traj_a.write_text('{}', encoding='utf-8')
        traj_b.write_text('{}', encoding='utf-8')
        audit = self.root / 'audit.json'
        review = self.root / 'review.json'
        audit.write_text(json.dumps({'passed': True, 'trajectory_count': 2,
                                     'trajectories': [str(traj_a.resolve()), str(traj_b.resolve())]}),
                         encoding='utf-8')
        review.write_text(json.dumps({'model': 'GPT-6.3 Astra', 'approved': True,
                                      'trajectories': [str(traj_a.resolve()), str(traj_b.resolve())]}),
                          encoding='utf-8')
        self._call(record_teleop_attempt, self.root, attempt_id='try1', case_id='case1',
                   authorization_id='ta1', success=True, wall_seconds=5, compute_seconds=8,
                   artifacts=[str(traj_a), str(traj_b)])
        # 自报通过的 JSON 与空轨迹不能充当程序审计。
        with self.assertRaises(TeacherCaseError):
            self._call(
                approve_teleop, self.root, approval_id='ok1', case_id='case1', attempt_id='try1',
                trajectory_a=traj_a, trajectory_b=traj_b, program_audit=audit,
                teacher_review=review, manager_authorization='ta1', dataset_path=dataset)

    def test_formal_pool_is_only_24000_to_24999(self):
        with self.assertRaises(TeacherCaseError):
            self._call(register_case, self.root, case_id='bad', checkpoint=self.checkpoint,
                       case_kind='formal_failure', failure_seed=23999)
        row = self._call(register_case, self.root, case_id='history', checkpoint=self.checkpoint,
                         case_kind='historical', failure_seed=22008)
        self.assertEqual(row['case_kind'], 'historical')

    def test_started_attempts_exhaust_budget_and_retry_remains_idempotent(self):
        self._call(register_case, self.root, case_id='case1', checkpoint=self.checkpoint,
                   case_kind='formal_failure', failure_seed=24001)
        self._manager('authorize_teleop', 'decision')
        self._call(authorize_teleop, self.root, case_id='case1', authorization_id='auth',
                   manager_decision_id='decision')
        for index in range(6):
            self._call(start_teleop_attempt, self.root, case_id='case1',
                       authorization_id='auth', attempt_id=str(index))
        self._call(start_teleop_attempt, self.root, case_id='case1',
                   authorization_id='auth', attempt_id='5')
        with self.assertRaises(TeacherCaseError):
            self._call(start_teleop_attempt, self.root, case_id='case1',
                       authorization_id='auth', attempt_id='6')
        self.assertEqual(stage_budget(self.root, 'S4')['total_attempts'], 6)

    def test_parent_chain_counts_callback_and_rejects_wrong_identity(self):
        parent = self.root
        child = parent.parent / 'callback'
        child.mkdir()
        self._call(register_case, parent, case_id='case1', checkpoint=self.checkpoint,
                   case_kind='formal_failure', failure_seed=24001)
        self._manager('authorize_teleop', 'decision')
        self._call(authorize_teleop, parent, case_id='case1', authorization_id='auth',
                   manager_decision_id='decision')
        self._call(start_teleop_attempt, parent, case_id='case1',
                   authorization_id='auth', attempt_id='parent-try')
        fake = SimpleNamespace(LOCK_EX=1, LOCK_NB=2, flock=lambda *args: None)
        with mock.patch('a3_teacher.ledger.fcntl', fake):
            with Ledger(parent) as ledger:
                ledger.add('node_started', node_id='n1', attempt=1, command='test', gpu='0',
                           render='cpu', started_at='test', pid=0)
                ledger.add('node_evaluated', node_id='n1', attempt=1, step=1,
                           checkpoint=str(self.checkpoint), panel='confirmation', metrics={},
                           old_group_metrics={}, valid=True)
                ledger.add('node_stopped', node_id='n1', attempt=1, reason='confirmation_failed',
                           best_checkpoint=str(self.checkpoint), decision_id='stop')
                ledger.add('loop_decision', node_id='n1', decision_id='callback', action='callback',
                           contract_check=True, evidence={'next_node_id': 'n2',
                                                        'next_experiment': str(child)})
            contract = json.loads((parent / 'contract.json').read_text())
            contract.update(node_id='n2', parent_node_id='n1', parent_experiment=str(parent),
                            callback_of='n1', callback_index=1, changed_factor='lr',
                            training={'initial_checkpoint': str(self.checkpoint), 'lr': 0.2})
            contract_path = child / 'contract.json'
            contract_path.write_text(json.dumps(contract), encoding='utf-8')
            with Ledger(child) as ledger:
                ledger.add('experiment_registered', purpose='test', contract='c1', node_id='n2',
                           contract_path=str(contract_path))
                with mock.patch('a3_teacher.course_node.validate_node_parent', return_value={}):
                    ledger.add('node_created', node_id='n2', stage='S4', contract_id='c1',
                               parent_node_id='n1', parent_experiment=str(parent),
                               contract=str(contract_path), data_manifest='manifest.json',
                               initial_checkpoint=str(self.checkpoint), best_checkpoint=None,
                               metrics={}, old_group_metrics={}, budget={}, budget_used={})
        self.assertEqual(stage_budget(child, 'S4')['total_attempts'], 1)
        contract['parent_node_id'] = 'other'
        contract_path.write_text(json.dumps(contract), encoding='utf-8')
        with self.assertRaises(TeacherCaseError):
            stage_budget(child, 'S4')

    def _approval_fixture(self, archive_case=None):
        from tests.test_teleop_export import TeleopExportTest

        dataset, paths, tracks = TeleopExportTest()._fixture(self.root)
        identity = {'archive_id': str(self.root / 'archive'),
                    'checkpoint': str(self.checkpoint), 'task': 'prefilled',
                    'seed': 24001, 'repeat': 1, 'attempt': 1}
        self._call(register_case, self.root, case_id='case1', checkpoint=self.checkpoint,
                   case_kind='formal_failure', failure_seed=24001,
                   archive_case=identity if archive_case is None else archive_case)
        self._manager('authorize_teleop', 'decision')
        self._call(authorize_teleop, self.root, case_id='case1', authorization_id='auth',
                   manager_decision_id='decision')
        self._call(start_teleop_attempt, self.root, case_id='case1',
                   authorization_id='auth', attempt_id='try1')
        self._call(record_teleop_attempt, self.root, case_id='case1',
                   authorization_id='auth', attempt_id='try1', success=True,
                   wall_seconds=1, compute_seconds=1, artifacts=list(map(str, paths)))
        audit = {'ok': True, 'case': identity}
        review = {'model': 'GPT-6.3 Astra', 'approved': True, 'case_id': 'case1',
                  'attempt_id': 'try1', 'session_id': 'session', 'call_id': 'call',
                  'trajectories': list(map(str, paths))}
        receipt = {'role': 'teacher', 'provider': 'yundou-gpt',
                   'actual_model': 'gpt-6.3-astra', 'case_id': 'case1',
                   'session_id': 'session', 'call_id': 'call', 'time': 'synthetic',
                   'structured_result': [{'message': {'content': json.dumps(review)}}]}
        (self.root / 'model_calls').mkdir()
        for name, value in (('audit.json', audit), ('review.json', review),
                            ('model_calls/call.json', receipt)):
            (self.root / name).write_text(json.dumps(value), encoding='utf-8')
        fields = dict(approval_id='ok1', case_id='case1', attempt_id='try1',
                      trajectory_a=str(paths[0]), trajectory_b=str(paths[1]),
                      program_audit=str(self.root / 'audit.json'),
                      teacher_review=str(self.root / 'review.json'),
                      manager_authorization='auth', dataset_path=str(dataset),
                      host_receipt=str(self.root / 'model_calls/call.json'))
        return fields, audit, tracks

    def _direct_approval(self, fields):
        with Ledger(self.root) as ledger:
            return ledger.add('teleop_approved', **fields, teacher_model='GPT-6.3 Astra',
                              approval_experiment=str(self.root))

    def test_approval_and_direct_ledger_reject_each_wrong_identity_field(self):
        fields, audit, tracks = self._approval_fixture()
        identity = audit['case'].copy()
        with mock.patch('a3_teacher.teleop.audit_saved_pair', return_value=audit), \
                mock.patch('a3_teacher.teleop_export._sources', return_value=tracks):
            for key in identity:
                with self.subTest(field=key):
                    audit['case'] = {**identity, key: (identity[key] + 1
                                      if isinstance(identity[key], int) else identity[key] + '-other')}
                    Path(fields['program_audit']).write_text(json.dumps(audit), encoding='utf-8')
                    with self.assertRaisesRegex(TeacherCaseError, '完整身份不同'):
                        self._call(approve_teleop, self.root, **fields)
                    with self.assertRaisesRegex(TeacherCaseError, '完整身份不同'):
                        self._call(self._direct_approval, fields)
            audit['case'] = identity
            Path(fields['program_audit']).write_text(json.dumps(audit), encoding='utf-8')
            row = self._call(approve_teleop, self.root, **fields)
            self.assertEqual(row['event'], 'teleop_approved')
            self.assertEqual(self._call(approve_teleop, self.root, **fields)['seq'], row['seq'])

    def test_direct_ledger_rejects_incomplete_registered_identity(self):
        fields, audit, tracks = self._approval_fixture(archive_case={})
        audit['case'] = {}
        with mock.patch('a3_teacher.teleop.audit_saved_pair', return_value=audit):
            with self.assertRaisesRegex(TeacherCaseError, '完整档案身份'):
                self._call(self._direct_approval, fields)

    def test_export_float32_rounding_and_video_tampering(self):
        import numpy as np
        import pyarrow as pa
        import pyarrow.parquet as pq

        fields, audit, tracks = self._approval_fixture()
        root = Path(fields['dataset_path'])
        rows = pq.read_table(root / 'data/part.parquet').to_pylist()
        for row, original in zip(rows, [r for t in tracks for r in t['records']]):
            for key, source in (('observation.state', 'left8_state'), ('action', 'left8_action')):
                original[source] = [0.1] * 8
                row[key] = np.asarray(original[source], dtype=np.float32).tolist()
                self.assertNotEqual(row[key], original[source])
        pq.write_table(pa.Table.from_pylist(rows), root / 'data/part.parquet')
        with mock.patch('a3_teacher.teleop_export._sources', return_value=tracks):
            self.assertEqual(validate_export(fields), {'episode_count': 2, 'frame_count': 4})
            video = root / 'videos/observation.images.right_wrist/chunk-000'
            (video / 'file-000.mp4').write_bytes((video / 'file-001.mp4').read_bytes())
            with self.assertRaisesRegex(TeacherCaseError, '三路视频'):
                validate_export(fields)
            with mock.patch('a3_teacher.teleop.audit_saved_pair', return_value=audit):
                with self.assertRaisesRegex(TeacherCaseError, '三路视频'):
                    self._call(self._direct_approval, fields)

    def test_export_rejects_failed_or_invalid_validator_counts(self):
        fields = dict(trajectory_a='a', trajectory_b='b', dataset_path='dataset')
        for result in ({'ok': False, 'reasons': ['missing video']},
                       {'ok': True, 'episodes': 2, 'frames': True},
                       {'ok': True, 'episodes': 1, 'frames': 4}):
            with self.subTest(result=result), mock.patch(
                    'a3_teacher.teleop.validate_saved_export', return_value=result):
                with self.assertRaises(TeacherCaseError):
                    validate_export(fields)


if __name__ == '__main__':
    unittest.main()
