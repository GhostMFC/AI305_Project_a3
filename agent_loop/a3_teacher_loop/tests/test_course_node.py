"""Targeted CPU checks for explicit course-node registration."""

import json
from pathlib import Path
import tempfile
import unittest

from a3_teacher.contract import build_contract, create_contract
from a3_teacher.course_node import NodeError, register_node, validate_external_parent
from a3_teacher.ledger import Ledger, read_ledger, fcntl
from a3_teacher.loop import build_status


@unittest.skipIf(fcntl is None, 'Real ledger locking requires Linux/WSL')
class CourseNodeTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.model = self.base / 'model'
        self.model.mkdir()
        (self.model / 'config.json').write_text('{}')
        self.manifest = self.base / 'manifest.json'
        self.manifest.write_text(json.dumps({'schema_version': 1, 'manifest_id': 'test',
            'episodes': [{'stage': 'S1-A', 'source': 'test', 'path': str(self.model),
                          'episode_count': 1, 'frame_count': 2}]}))
        self.root = self.base / 'exp'

    def contract(self, node_id='s1a', stage='S1-A', **extra):
        value = build_contract(purpose='node test', parent_dir=self.model,
            budget={'wall_hours': 8}, training={'steps': 100, 'decay_steps': 100,
            'warmup_steps': 0, 'seed': 1, 'replay_ratio': 0.0 if stage == 'S1-A' else 0.5,
            'initial_checkpoint': str(self.model)})
        value.update(stage=stage, node_id=node_id, data_manifest=str(self.manifest), **extra)
        return create_contract(self.base / 'contracts', value)

    def test_register_idempotent_and_contract_bound(self):
        path, contract = self.contract()
        self.assertTrue(register_node(self.root, path)['created'])
        before = (self.root / 'events.jsonl').read_bytes()
        self.assertFalse(register_node(self.root, path)['created'])
        self.assertEqual(before, (self.root / 'events.jsonl').read_bytes())
        rows, _ = read_ledger(self.root)
        self.assertEqual([r['event'] for r in rows], ['experiment_registered', 'node_created'])
        self.assertEqual(rows[0]['contract'], contract['contract_id'])

    def test_other_contract_rejected_without_appending(self):
        first, _ = self.contract()
        register_node(self.root, first)
        before = (self.root / 'events.jsonl').read_bytes()
        second, _ = self.contract(node_id='other')
        with self.assertRaises(NodeError):
            register_node(self.root, second)
        self.assertEqual(before, (self.root / 'events.jsonl').read_bytes())

    def test_resume_registration_crash_window(self):
        path, contract = self.contract()
        with Ledger(self.root) as ledger:
            ledger.add('experiment_registered', purpose=contract['purpose'],
                       contract=contract['contract_id'], contract_path=str(path), node_id='s1a')
        self.assertTrue(register_node(self.root, path)['created'])
        self.assertEqual(len(read_ledger(self.root)[0]), 2)

    def test_later_stage_without_parent_rejected_before_write(self):
        path, _ = self.contract('s1b', 'S1-B')
        with self.assertRaises(NodeError):
            register_node(self.root, path)
        self.assertFalse(self.root.exists())

    def test_wrong_manifest_stage_rejected(self):
        value = json.loads(self.manifest.read_text())
        value['episodes'][0]['stage'] = 'S2'
        self.manifest.write_text(json.dumps(value))
        path, _ = self.contract()
        with self.assertRaises(NodeError):
            register_node(self.root, path)

    def test_external_registration_and_forged_parent_evidence(self):
        path, _ = self.contract()
        register_node(self.root, path)
        checkpoint = self.root / 'best.ckpt'
        checkpoint.mkdir()
        (checkpoint / 'config.json').write_text('{}')
        child_path, child = self.contract('s1b', 'S1-B', parent_node_id='s1a',
                                          parent_experiment=str(self.root))
        child['training']['initial_checkpoint'] = str(checkpoint)
        child_manifest = self.base / 'child_manifest.json'
        new_data = self.base / 'new_data'
        new_data.mkdir()
        value = json.loads(self.manifest.read_text())
        value['episodes'].append({'stage': 'S1-B', 'source': 'new', 'path': str(new_data),
                                  'episode_count': 1, 'frame_count': 2})
        child_manifest.write_text(json.dumps(value))
        child['data_manifest'] = str(child_manifest)
        child_path, child = create_contract(self.base / 'contracts', child)
        with self.assertRaises(NodeError):
            validate_external_parent(self.root, child_contract=child, child_root=self.base / 'child')
        with Ledger(self.root) as ledger:
            ledger.add('node_started', node_id='s1a', attempt=1, command='test',
                       gpu='0', render='egl', started_at='test', pid=0)
            ledger.add('node_evaluated', node_id='s1a', attempt=1, step=100,
                       checkpoint='best.ckpt', panel='dev', metrics={}, old_group_metrics={}, valid=True)
            ledger.add('node_stopped', node_id='s1a', attempt=1, reason='test',
                       best_checkpoint='best.ckpt', decision_id='stop')
            ledger.add('loop_decision', node_id='s1a', decision_id='advance',
                       action='advance', evidence={'test': True}, contract_check=True)
            ledger.add('node_advanced', node_id='s1a', next_node_id='s1b', decision_id='advance',
                       next_experiment=str(self.base / 'child'))
        evidence = validate_external_parent(self.root, child_contract=child,
                                            child_root=self.base / 'child')
        self.assertEqual(evidence['checkpoint'], str(checkpoint))
        self.assertEqual(build_status(self.root)['nodes'][0]['status'], 'invalid')
        self.assertTrue(register_node(self.base / 'child', child_path)['created'])
        self.assertFalse(register_node(self.base / 'child', child_path)['created'])
        self.assertEqual(build_status(self.root)['nodes'][0]['status'], 'completed')
        self.assertEqual(build_status(self.base / 'child')['frontier'], ['s1b'])
        forged_root = self.base / 'forged'
        child_event = read_ledger(self.base / 'child')[0][-1]
        fields = {k: v for k, v in child_event.items()
                  if k not in ('schema_version', 'seq', 'time', 'experiment_id', 'event')}
        with Ledger(forged_root) as ledger:
            ledger.add('experiment_registered', purpose=child['purpose'], contract=child['contract_id'],
                       contract_path=str(child_path), node_id='s1b')
            with self.assertRaisesRegex(NodeError, '子节点或子实验路径不匹配'):
                ledger.add('node_created', **fields)
        child['training']['initial_checkpoint'] = str(self.model)
        with self.assertRaisesRegex(NodeError, '选定的检查点'):
            validate_external_parent(self.root, child_contract=child, child_root=self.base / 'child')
        child['training']['initial_checkpoint'] = str(checkpoint)
        with self.assertRaisesRegex(NodeError, '子节点或子实验路径不匹配'):
            validate_external_parent(self.root, child_contract=child, child_root=self.base / 'fake')
        child['parent_node_id'] = 'fake'
        with self.assertRaisesRegex(NodeError, '父节点身份不一致'):
            validate_external_parent(self.root, child_contract=child, child_root=self.base / 'child')
        child['parent_node_id'] = 's1a'
        child['stage'] = 'S1-A'
        with self.assertRaisesRegex(NodeError, '同阶段回调'):
            validate_external_parent(self.root, child_contract=child, child_root=self.base / 'child')
        with Ledger(self.root) as ledger:
            ledger.add('node_needs_review', node_id='s1a', review_id='review',
                       reason='父证据需复核', evidence={})
        self.assertEqual(build_status(self.base / 'child')['nodes'][0]['status'], 'invalid')
        self.assertEqual(build_status(self.base / 'child')['frontier'], [])


if __name__ == '__main__':
    unittest.main()
