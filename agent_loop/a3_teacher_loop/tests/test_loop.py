"""课程 loop 状态重放和恢复不自动执行训练。"""
import json
import contextlib
import io
import tempfile
import unittest
from unittest import mock
from pathlib import Path

from a3_teacher.ledger import Ledger
from a3_teacher.loop import build_status, resume
from a3_teacher.contract import build_contract, create_contract
from a3_teacher.__main__ import main as cli_main


def create_node(ledger, root, node_id='s1a', stage='S1-A', parent=None,
                contract_id='c1', pid=0):
    (root / 'manifest.json').write_text('{}')
    (root / 'parent.ckpt').write_text('parent')
    model = root / 'model'
    model.mkdir(exist_ok=True)
    (model / 'config.json').write_text('{"type":"smolvla"}')
    (model / 'a3_inference_manifest.json').write_text('{"repo_id":"test/model"}')
    contracts = root / 'contracts'
    contract_path, contract = create_contract(contracts, build_contract(
        purpose='loop test', parent_dir=model))
    actual_id = contract['contract_id']
    ledger.add('experiment_registered', purpose='loop test', contract=actual_id,
               contract_path=str(contract_path))
    ledger.add('node_created', node_id=node_id, stage=stage, contract_id=actual_id,
               parent_node_id=parent, contract=str(contract_path),
               data_manifest='manifest.json', initial_checkpoint='parent.ckpt',
               best_checkpoint=None, metrics={}, old_group_metrics={},
               budget={'wall_hours': 8}, budget_used={})
    ledger.add('node_started', node_id=node_id, attempt=1, command='train',
               gpu='0', render='egl', started_at='now', pid=pid)
    return actual_id


class LoopTest(unittest.TestCase):
    def test_documented_cli_form_accepts_loop_subcommand(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / 'exp'
            root.mkdir()
            with Ledger(root) as ledger:
                create_node(ledger, root)
            with contextlib.redirect_stdout(io.StringIO()):
                with mock.patch('sys.argv', ['a3_teacher', 'loop', 'loop',
                                             'status', str(root)]):
                    cli_main()

    def test_status_and_resume_rebuild_cache_without_advancing(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / 'exp'
            root.mkdir()
            checkpoint = root / 'best.ckpt'
            checkpoint.write_text('weights')
            with Ledger(root) as ledger:
                actual_id = create_node(ledger, root, pid=123456)
                ledger.add('node_evaluated', node_id='s1a', exam_id='e1', step=1000,
                           checkpoint='best.ckpt', panel='dev', attempt=1,
                           metrics={'perfect_rate': 0.5}, old_group_metrics={}, valid=True)
            before = (root / 'events.jsonl').read_text()
            status = build_status(root, contract_id=actual_id)
            self.assertEqual(status['nodes'][0]['status'], 'stopped_unknown')
            result = resume(root, contract_id=actual_id)
            self.assertFalse(result['training_started'])
            self.assertFalse(result['advanced_automatically'])
            self.assertTrue((root / 'graph.json').is_file())
            self.assertEqual((root / 'events.jsonl').read_text(), before)
            self.assertEqual(json.loads((root / 'graph.json').read_text())['frontier'], [])

    def test_contract_mismatch_blocks_old_node(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with Ledger(root) as ledger:
                actual_id = create_node(ledger, root, pid=123456)
            status = build_status(root, contract_id='new')
            self.assertEqual(status['nodes'][0]['status'], 'invalid')

    def test_deleted_graph_rebuilds_from_ledger_without_writes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / 'exp'
            root.mkdir()
            with Ledger(root) as ledger:
                actual_id = create_node(ledger, root, pid=123456)
            cache = root / 'graph.json'
            cache.write_text('{"stale":true}')
            events_before = (root / 'events.jsonl').read_bytes()
            contract_id = actual_id
            result = resume(root, contract_id=contract_id, active_pids=(123456,))
            self.assertEqual(result['status']['nodes'][0]['status'], 'running')
            self.assertEqual((root / 'events.jsonl').read_bytes(), events_before)
            first = json.loads(cache.read_text())
            cache.unlink()
            resume(root, contract_id=contract_id, active_pids=(123456,))
            second = json.loads(cache.read_text())
            first.pop('ledger', None)
            second.pop('ledger', None)
            self.assertEqual(first['nodes'], second['nodes'])
            self.assertEqual(first['frontier'], second['frontier'])

    def test_missing_manifest_requires_review(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / 'exp'
            root.mkdir()
            with Ledger(root) as ledger:
                actual_id = create_node(ledger, root)
            (root / 'manifest.json').unlink()
            status = build_status(root, contract_id=actual_id)
            self.assertEqual(status['nodes'][0]['status'], 'needs_review')

    def test_latest_evaluation_does_not_replace_best(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ('best.ckpt', 'last.ckpt'):
                (root / name).write_text('weights')
            with Ledger(root) as ledger:
                contract_id = create_node(ledger, root)
                for step, checkpoint, rate in ((1000, 'best.ckpt', .8),
                                               (2000, 'last.ckpt', .5)):
                    ledger.add('node_evaluated', node_id='s1a', step=step,
                               checkpoint=checkpoint, panel='dev', attempt=1,
                               metrics={'perfect_rate': rate}, old_group_metrics={}, valid=True)
            node = build_status(root, contract_id=contract_id)['nodes'][0]
            self.assertEqual(Path(node['best_checkpoint']).name, 'best.ckpt')
            self.assertEqual(node['latest_valid_evaluation']['step'], 2000)

    def test_completed_node_without_advance_is_not_frontier_of_next_stage(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / 'exp'
            root.mkdir()
            (root / 'manifest.json').write_text('{}')
            (root / 'parent.ckpt').write_text('parent')
            (root / 'best.ckpt').write_text('best')
            with Ledger(root) as ledger:
                actual_id = create_node(ledger, root, pid=0)
                ledger.add('node_evaluated', node_id='s1a', exam_id='e1', step=1000,
                           checkpoint='best.ckpt', panel='dev', attempt=1,
                           metrics={}, old_group_metrics={}, valid=True)
                ledger.add('node_stopped', node_id='s1a', attempt=1, reason='plateau',
                           best_checkpoint='best.ckpt', decision_id='d1')
                with self.assertRaises(Exception):
                    ledger.add('node_created', node_id='s1b', stage='S1-B',
                               contract_id='c1', parent_node_id='s1a', contract='c2',
                               data_manifest='manifest.json', initial_checkpoint='best.ckpt',
                               best_checkpoint=None, metrics={}, old_group_metrics={},
                               budget={'wall_hours': 8}, budget_used={})
            self.assertFalse((root / 'graph.json').exists())
            # 查询必须只读；缺少推进事件不能生成下一阶段 frontier。
            self.assertTrue((root / 'events.jsonl').is_file())
            status = build_status(root, contract_id=actual_id)
            self.assertEqual(status['nodes'][0]['status'], 'stopped')
            self.assertEqual(status['frontier'], [])


if __name__ == '__main__':
    unittest.main()
