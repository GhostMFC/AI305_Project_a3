"""视觉账本、证据范围和失败停止测试；夹具不代表真实模型调用。"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from types import SimpleNamespace
from a3_teacher.recovery_archive_vision import (CASES, CAMERAS, TASK, authorize_archive_point,
                                               identity, record, save, verify)
from a3_teacher.recovery_subagent import Request
from a3_teacher.ledger import Ledger, LedgerBusy


class ArchiveVision(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.bound = identity(next(iter(CASES)), '20261219_145000_000001')
        self.work = Path(temp.name, self.bound['request_id'])
        self.work.mkdir()
        rows = [dict(step=t, state=[0] * 16, applied_action=[0] * 16,
                     images={cam: f'{t:04d}_{cam}.png' for cam in CAMERAS}) for t in range(10, 15)]
        for row in rows:
            for name in row['images'].values():
                (self.work / name).write_bytes(b'\x89PNG\r\n\x1a\n')
        self.req = Request(self.bound['request_id'], 'archive_visual_diagnosis',
                           dict(self.bound, instruction=TASK, rows=rows), self.bound['case_id'])
        save(self.work / 'request.json', self.req.as_dict())
        self.diagnosis = dict(self.bound, assessment='suspected_anomaly', failure_phase='grasp', explanation='测试',
                              viewed_steps=list(range(10, 15)), evidence_steps=list(range(10, 15)),
                              far_step=10, near_step=11, first_error_step=11, first_visible_step=12, consequence_step=14)

    def host(self, **patch):
        return dict(self.bound, status='ok', raw_response=json.dumps(self.diagnosis), agent='test-fixture',
                    failure_phase='grasp', elapsed_seconds=1.2) | patch

    def test_timeline_and_evidence_fail_closed(self):
        self.assertTrue(verify(self.diagnosis, self.req)['visual_points'])
        for change in (dict(evidence_steps=[99]), dict(viewed_steps=[10, 11]), dict(first_visible_step=15),
                       dict(consequence_step=11), dict(near_step=13), dict(assessment='insufficient_evidence'),
                       dict(case_id='other'), dict(model='other'), dict(request_id='other')):
            with self.subTest(change=change), self.assertRaises(ValueError):
                verify(self.diagnosis | change, self.req)

    def test_insufficient_is_verified_without_points(self):
        response = self.diagnosis | dict(assessment='insufficient_evidence', near_step=None, far_step=None)
        self.assertFalse(verify(response, self.req)['visual_points'])

    def test_no_runner_records_unavailable_once(self):
        first = record(self.work)
        self.assertEqual(first['event'], 'visual_subagent_unavailable')
        self.assertEqual(record(self.work), first)
        self.assertFalse((self.work / 'response.json').exists())

    def test_exact_dispatch_receive_and_idempotency(self):
        self.assertEqual(record(self.work, dispatch=True), record(self.work, dispatch=True))
        with self.assertRaises(ValueError):
            record(self.work, lambda _: self.host())
        ready = record(self.work, lambda _: self.host(), receive=True)
        self.assertEqual(ready['event'], 'visual_subagent_diagnosis_verified')
        self.assertEqual(record(self.work, lambda _: self.fail('重复调用'), receive=True), ready)
        with Ledger(self.work, windows_host=True) as lock:
            self.assertEqual(len(lock.rows), 3)
            with self.assertRaises(LedgerBusy):
                Ledger(self.work, windows_host=True)

    def test_takeover_only_allows_original_frozen_points(self):
        case = self.bound['case_id']
        archive = SimpleNamespace(directory=Path('runs', case, 'seed_22001', 'diagnostic', 'seed_22001'), seed=22001)
        record(self.work, lambda _: self.host())
        with self.assertRaisesRegex(ValueError, '实际读图审计'):
            authorize_archive_point(archive, 11, self.work, 'near')
        from a3_teacher.recovery_dsh_receipt import append_audit
        append_audit(self.work, self.host(host_origin={'viewed_steps': list(range(10, 15))}))
        authorize_archive_point(archive, 11, self.work, 'near')
        authorize_archive_point(archive, 10, self.work, 'far')
        for changed, step, side in [(archive, 12, 'near'), (archive, 11, 'far'),
                                    (SimpleNamespace(directory=Path('near-child'), seed=22001), 10, 'far')]:
            with self.assertRaises(ValueError):
                authorize_archive_point(changed, step, self.work, side)

    def test_phase_mismatch_is_logged(self):
        event = record(self.work, lambda _: self.host(failure_phase='lift'))
        self.assertEqual(event['event'], 'visual_subagent_rejected')
        self.assertFalse((self.work / 'diagnosis.json').exists())

    def test_unauthorized_case_and_hidden_request_field(self):
        with self.assertRaises(ValueError):
            identity('other-archive', self.bound['request_id'])
        raw = self.req.as_dict()
        raw['payload']['physics'] = 'not allowed'
        (self.work / 'request.json').write_text(json.dumps(raw), encoding='utf-8')
        with self.assertRaises(ValueError):
            record(self.work, lambda _: self.fail('不应调用'))


if __name__ == '__main__':
    unittest.main()
