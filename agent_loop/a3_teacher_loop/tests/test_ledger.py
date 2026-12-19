"""账本故障注入：尾行截断、坏行、重复登记、前置条件、第二个写入者。"""
import json
from pathlib import Path
import tempfile
import unittest

from a3_teacher.ledger import (DuplicateEvent, Ledger, LedgerBusy, LedgerCorrupt,
                               LedgerError, read_ledger)


class LedgerTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name) / 'exp_20261209_120000_001'
        self.root.mkdir()

    def tearDown(self):
        self.temp.cleanup()

    def _basic(self, ledger):
        ledger.add('experiment_registered', purpose='test', contract='c1')
        ledger.add('exam_started', exam_id='e1', model='m', task='2x5',
                   profile='basic', seeds=[1, 2], max_steps=6000)

    def test_append_and_state(self):
        with Ledger(self.root) as ledger:
            self._basic(ledger)
            (self.root / 'summary.json').write_text('{}')
            ledger.add('seed_completed', exam_id='e1', seed=1, repeat=1, attempt=1, valid=True,
                       success=True, steps=400)
            ledger.add('exam_completed', exam_id='e1', summary='summary.json')
            state = ledger.state()
        self.assertEqual(state['events'], 4)
        self.assertEqual(state['exams']['e1']['completed'][1]['steps'], 400)
        self.assertEqual(state['exams']['e1']['summary'], 'summary.json')

    def test_duplicate_rejected(self):
        with Ledger(self.root) as ledger:
            self._basic(ledger)
            ledger.add('seed_completed', exam_id='e1', seed=1, repeat=1, attempt=1, valid=True,
                       success=True, steps=400)
            with self.assertRaises(DuplicateEvent):
                ledger.add('seed_completed', exam_id='e1', seed=1, attempt=1,
                           valid=True, success=True, steps=400)

    def test_prerequisite_rejected(self):
        with Ledger(self.root) as ledger:
            with self.assertRaises(LedgerError):
                ledger.add('branch_result', role='control', run_id='b1',
                           receipt='missing.json')

    def test_artifact_must_exist_and_stay_inside(self):
        with Ledger(self.root) as ledger:
            self._basic(ledger)
            with self.assertRaises(LedgerError):
                ledger.add('exam_completed', exam_id='e1', summary='nope.json')
            with self.assertRaises(LedgerError):
                ledger.add('exam_completed', exam_id='e1', summary='/etc/hosts')

    def test_tail_truncation_recovered(self):
        with Ledger(self.root) as ledger:
            self._basic(ledger)
        with (self.root / 'events.jsonl').open('ab') as stream:
            stream.write(b'{"schema_version":1,"seq":3')
        rows, status = read_ledger(self.root)
        self.assertTrue(status['tail_partial'])
        self.assertEqual(len(rows), 2)
        with Ledger(self.root) as ledger:
            self.assertTrue(ledger.tail_partial)
            self.assertEqual(len(ledger.rows), 2)
        self.assertTrue(list(self.root.glob('events_partial_*.json')))
        rows, status = read_ledger(self.root)
        self.assertFalse(status['tail_partial'])

    def test_middle_corruption_stops(self):
        with Ledger(self.root) as ledger:
            self._basic(ledger)
        with (self.root / 'events.jsonl').open('ab') as stream:
            stream.write(b'not json\n')
            stream.write(b'{}\n')
        with self.assertRaises(LedgerCorrupt):
            Ledger(self.root)

    def test_frame_without_attempt_rejected(self):
        with Ledger(self.root) as ledger:
            with self.assertRaises(LedgerError):
                ledger.add('frame_recorded', attempt_id='a1', step=1)

    def test_completion_without_receipt_rejected(self):
        with Ledger(self.root) as ledger:
            ledger.add('attempt_registered', attempt_id='a1', run_id='b1')
            ledger.add('frame_recorded', attempt_id='a1', step=1)
            with self.assertRaises(LedgerError):
                ledger.add('attempt_completed', attempt_id='a1', confirmed_step=1)

    def test_tampered_receipt_detected(self):
        with Ledger(self.root) as ledger:
            ledger.add('branch_bound', role='control', run_id='b1')
            (self.root / 'receipt.json').write_text('{"ok": true}')
            ledger.add('branch_result', role='control', run_id='b1',
                       receipt='receipt.json')
        (self.root / 'receipt.json').write_text('{"ok": false}')
        with self.assertRaises(LedgerCorrupt):
            Ledger(self.root)

    def test_second_writer_rejected(self):
        first = Ledger(self.root)
        try:
            with self.assertRaises(LedgerBusy):
                Ledger(self.root)
        finally:
            first.close()

    def test_summary_is_cache_only(self):
        with Ledger(self.root) as ledger:
            self._basic(ledger)
            ledger.add('note', text='hello')
            state = ledger.state()
        self.assertEqual(state['notes'], ['hello'])

    def test_repeat_rows_not_duplicate(self):
        with Ledger(self.root) as ledger:
            self._basic(ledger)
            for repeat in (1, 2):
                ledger.add('seed_completed', exam_id='e1', seed=1, repeat=repeat,
                           attempt=1, valid=True, success=True, steps=400)
            state = ledger.state()
        self.assertEqual(len(state['exams']['e1']['runs']), 2)

    def test_takeover_event_requires_unique_id(self):
        with Ledger(self.root) as ledger:
            ledger.add('takeover_completed', takeover_id='t1', archive='a',
                       start_step=1201, feasible=True, success=True)
            with self.assertRaises(DuplicateEvent):
                ledger.add('takeover_completed', takeover_id='t1', archive='a',
                           start_step=1201, feasible=True, success=True)

    def test_course_node_prerequisites_and_state(self):
        with Ledger(self.root) as ledger:
            ledger.add('node_created', node_id='n1', stage='S1-A',
                       contract_id='c1', parent_node_id=None, contract='c1.json',
                       data_manifest='manifest.json', initial_checkpoint='parent',
                       best_checkpoint=None, metrics={}, old_group_metrics={},
                       budget={'wall_hours': 8}, budget_used={})
            with self.assertRaises(LedgerError):
                ledger.add('node_stopped', node_id='n1', attempt=1, reason='done',
                           best_checkpoint='missing', decision_id='d1')
            ledger.add('node_started', node_id='n1', attempt=1, command='train',
                       gpu='0', render='egl', started_at='now', pid=0)
            (self.root / 'checkpoint').write_text('x')
            ledger.add('node_evaluated', node_id='n1', exam_id='e1', step=1000,
                       checkpoint='checkpoint', panel='dev', attempt=1, metrics={},
                       old_group_metrics={}, valid=False)
            state = ledger.state()
        self.assertEqual(state['nodes']['n1']['status'], 'running')
        self.assertEqual(len(state['nodes']['n1']['evaluations']), 1)

    def test_node_advance_requires_stop_and_child_follows_advance(self):
        with Ledger(self.root) as ledger:
            common = {'contract_id': 'c1', 'contract': 'c1.json',
                      'data_manifest': 'manifest.json', 'initial_checkpoint': 'parent',
                      'best_checkpoint': None, 'metrics': {}, 'old_group_metrics': {},
                      'budget': {'wall_hours': 8}, 'budget_used': {}}
            ledger.add('node_created', node_id='a', stage='S1-A', parent_node_id=None,
                       **common)
            ledger.add('node_started', node_id='a', attempt=1, command='train', gpu='0',
                       render='egl', started_at='now', pid=0)
            with self.assertRaises(LedgerError):
                ledger.add('node_advanced', node_id='a', next_node_id='b', decision_id='d1')
            ledger.add('node_stopped', node_id='a', attempt=1, reason='planned',
                       best_checkpoint='parent', decision_id='d0')
            ledger.add('node_advanced', node_id='a', next_node_id='b', decision_id='d1')
            ledger.add('node_created', node_id='b', stage='S1-B', parent_node_id='a',
                       **common)
            self.assertEqual(ledger.state()['frontier'], ['b'])


if __name__ == '__main__':
    unittest.main()
