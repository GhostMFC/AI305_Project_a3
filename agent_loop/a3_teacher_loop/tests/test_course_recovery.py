"""真实临时账本和合成报告的恢复测试；不启动进程、模型或训练。"""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from a3_teacher.contract import create_contract
from a3_teacher.course_node import register_node
from a3_teacher.ledger import Ledger, read_ledger, fcntl
from a3_teacher.loop import authorize_recovery, build_status, resume, LoopError


@unittest.skipIf(fcntl is None, '真实锁测试使用本机WSL')
class RecoveryLedgerTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / 'parent'
        self.root.mkdir()
        script = Path(__file__).resolve().parents[2] / 'implement-stage' / 'dual_astra_20261213_2022' / 'clean_drill.py'
        spec = importlib.util.spec_from_file_location('recovery_fixture', script)
        fixture = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fixture)
        self.fixture = fixture
        def freeze(directory, contract):
            confirmation = copy.deepcopy(contract['formal_panel'])
            for group in confirmation['groups'].values():
                group['seeds'] = list(range(22100, 22105))
            contract['confirmation_panel'] = confirmation
            return create_contract(directory, contract)
        with patch.object(fixture, 'create_contract', side_effect=freeze):
            self.path, self.contract = fixture.setup(self.root)
        _, self.checkpoint = fixture.previous._add_completed_job(self.root, self.contract)
        fixture.evaluation(self.root, self.contract, self.checkpoint)
        with Ledger(self.root) as ledger:
            ledger.add('node_stopped', node_id='n1', attempt=1, reason='synthetic stop',
                       best_checkpoint=str(self.checkpoint), decision_id='stop')
        self.confirm()

    def confirm(self):
        indices = {}
        with Ledger(self.root) as ledger:
            for task, group in self.contract['confirmation_panel']['groups'].items():
                exam = 'confirm-' + task
                indices[task] = [exam]
                budget = 12000 if task == '2x10' else 6000
                ledger.add('exam_started', exam_id=exam, node_id='n1', contract=self.contract['contract_id'],
                           model=str(self.checkpoint), task=task, profile='basic', seeds=group['seeds'],
                           repeats=2, max_steps=budget, panel='confirmation', diagnostic_mode='off')
                for seed in group['seeds']:
                    for repeat in (1, 2):
                        report = self.root / f'{exam}-{seed}-{repeat}.json'
                        report.write_text(json.dumps({'synthetic': True, 'episodes': [dict(
                            seed=seed, success=False, steps=10, cookies_in_target=0, safety_termination=True)]}))
                        ledger.add('seed_completed', exam_id=exam, node_id='n1', seed=seed, repeat=repeat,
                                   attempt=1, valid=True, success=False, steps=10, task=task, profile='basic',
                                   max_steps=budget, checkpoint=str(self.checkpoint), report=str(report),
                                   started_at='2026-12-13T12:01:00+00:00', finished_at='2026-12-13T12:01:01+00:00')
                summary = self.root / f'{exam}-summary.json'
                summary.write_text('{}')
                ledger.add('exam_completed', exam_id=exam, summary=str(summary))
            ledger.add('node_evaluated', node_id='n1', contract_id=self.contract['contract_id'],
                       round_id=1, exam_ids=indices, checkpoint=str(self.checkpoint), panel='confirmation',
                       attempt=1, step=100, valid=True, metrics={}, old_group_metrics={})

    def child(self):
        child = copy.deepcopy(self.contract)
        child.update(node_id='callback', parent_node_id='n1', parent_experiment=str(self.root),
                     callback_of='n1', callback_index=1, changed_factor='lr')
        child['training'].update(lr=.00001, initial_checkpoint=str(self.checkpoint))
        path, value = create_contract(self.root / 'contracts', child)
        return path, value, Path(self.temp.name) / 'child'

    def test_real_callback_authorization_registration_and_resume(self):
        path, child, target = self.child()
        status = build_status(self.root)
        calls = []
        decision = authorize_recovery(self.root, action='confirmation_callback', decision_id='callback1',
            status_seq=status['status_seq'], contract_id=self.contract['contract_id'],
            child_contract_path=path, next_experiment=target, role_guard=lambda: calls.append('guard'))
        self.assertEqual(calls, ['guard'])
        self.assertFalse(target.exists())
        self.assertEqual(decision['evidence']['child_contract'], child)
        self.assertTrue(register_node(target, path)['created'])
        before = (self.root / 'events.jsonl').read_bytes()
        self.assertEqual(resume(target), resume(target))
        self.assertEqual(before, (self.root / 'events.jsonl').read_bytes())
        self.assertEqual(build_status(target)['frontier'], ['callback'])
        with self.assertRaises(LoopError):
            authorize_recovery(self.root, action='confirmation_callback', decision_id='callback2',
                status_seq=build_status(self.root)['status_seq'], contract_id=self.contract['contract_id'],
                child_contract_path=path, next_experiment=Path(self.temp.name) / 'other')

    def test_stale_identity_and_forged_direct_event_rejected(self):
        before = (self.root / 'events.jsonl').read_bytes()
        with self.assertRaises(LoopError):
            authorize_recovery(self.root, action='confirmation_callback', decision_id='stale',
                               status_seq=1, contract_id=self.contract['contract_id'])
        from a3_teacher.course_node import validate_recovery_event, NodeError
        rows, _ = read_ledger(self.root)
        with self.assertRaises((NodeError, KeyError)):
            validate_recovery_event(self.root, rows, dict(event='loop_decision', node_id='n1',
                action='confirmation_callback', contract_id=self.contract['contract_id'],
                status_seq=rows[-1]['seq'], evidence={'confirmation_failed': True}))
        self.assertEqual(before, (self.root / 'events.jsonl').read_bytes())

    def test_real_rollback_authorization_new_contract_and_forged_ratio(self):
        parent_rows, _ = read_ledger(self.root)
        baseline = next(r for r in parent_rows if r['event'] == 'node_evaluated' and r['panel'] == 'formal')
        current = Path(self.temp.name) / 'regressed'
        value = copy.deepcopy(self.contract)
        value.update(stage='S1-B', parent_node_id='n1', parent_experiment=str(self.root))
        value.pop('confirmation_panel')
        value['training'].update(initial_checkpoint=str(self.checkpoint), replay_ratio=.5)
        old = copy.deepcopy(value['formal_panel']['groups']['2x5'])
        old.update(kind='old', baseline={'evaluation_seq': baseline['seq'], 'group': '2x5'})
        value['formal_panel']['groups']['old-basic'] = old
        manifest = json.loads(Path(value['data_manifest']).read_text())
        dataset = Path(self.temp.name) / 'new-data'
        (dataset / 'meta').mkdir(parents=True)
        info = dataset / 'meta' / 'info.json'
        info.write_text('{}')
        manifest['episodes'].append(dict(stage='S1-B', source='synthetic-new', path=str(dataset),
            episode_count=1, frame_count=1, metadata_snapshot={'meta/info.json': {
                'size': info.stat().st_size, 'mtime_ns': info.stat().st_mtime_ns}}))
        manifest_path = Path(self.temp.name) / 's1b-manifest.json'
        manifest_path.write_text(json.dumps(manifest))
        value['data_manifest'] = str(manifest_path)
        path, value = create_contract(current / 'contracts', value)
        with Ledger(self.root) as ledger:
            ledger.add('loop_decision', node_id='n1', decision_id='advance', action='advance',
                       evidence={}, contract_check=True)
            ledger.add('node_advanced', node_id='n1', next_node_id='n1', decision_id='advance',
                       next_experiment=str(current))
        register_node(current, path)
        _, checkpoint = self.fixture.previous._add_completed_job(current, value)
        # 复用报告写入器，所有组失败使旧basic从0.5下降至0。
        indices = {}
        with Ledger(current) as ledger:
            for name, group in value['formal_panel']['groups'].items():
                task = group['tasks'][0]
                exam = 'regression-' + name
                indices[name] = [exam]
                budget = 12000 if task == '2x10' else 6000
                ledger.add('exam_started', exam_id=exam, node_id='n1', contract=value['contract_id'],
                           model=str(checkpoint), task=task, profile='basic', seeds=group['seeds'],
                           repeats=2, max_steps=budget, panel='formal', diagnostic_mode='off')
                for repeat in (1, 2):
                    report = current / f'{exam}-{repeat}.json'
                    report.write_text(json.dumps({'episodes': [dict(seed=22000, success=False,
                                                                   steps=budget, cookies_in_target=0)]}))
                    ledger.add('seed_completed', exam_id=exam, node_id='n1', seed=22000, repeat=repeat,
                               attempt=1, valid=True, success=False, steps=budget, task=task, profile='basic',
                               max_steps=budget, checkpoint=str(checkpoint), report=str(report),
                               started_at='2026-12-13T12:01:00+00:00', finished_at='2026-12-13T12:01:01+00:00')
                summary = current / f'{exam}-summary.json'
                summary.write_text('{}')
                ledger.add('exam_completed', exam_id=exam, summary=str(summary))
            ledger.add('node_evaluated', node_id='n1', contract_id=value['contract_id'], round_id=1,
                       exam_ids=indices, checkpoint=str(checkpoint), panel='formal', attempt=1,
                       step=100, valid=True, metrics={}, old_group_metrics={})
            ledger.add('node_stopped', node_id='n1', attempt=1, reason='regression',
                       best_checkpoint=str(checkpoint), decision_id='stop')
        recovery = copy.deepcopy(value)
        recovery.update(node_id='rollback', parent_node_id='n1', parent_experiment=str(current),
                        rollback_of='n1', changed_factor='replay_ratio')
        recovery['training'].update(replay_ratio=.65, initial_checkpoint=str(self.checkpoint))
        recovery_path, _ = create_contract(current / 'contracts', recovery)
        target = Path(self.temp.name) / 'rollback'
        authorize_recovery(current, action='rollback', decision_id='rollback',
                           status_seq=build_status(current)['status_seq'], contract_id=value['contract_id'],
                           child_contract_path=recovery_path, next_experiment=target)
        self.assertFalse(target.exists())
        self.assertEqual(build_status(current)['nodes'][0]['recovery']['replay_ratio'], .65)
        self.assertTrue(register_node(target, recovery_path)['created'])
        self.assertEqual(build_status(target)['frontier'], ['rollback'])
        with Ledger(current) as ledger, self.assertRaises(ValueError):
            ledger.add('node_rolled_back', node_id='n1', decision_id='rollback',
                       from_checkpoint=str(checkpoint), to_checkpoint=str(self.checkpoint), replay_ratio=.9)


if __name__ == '__main__':
    unittest.main()
