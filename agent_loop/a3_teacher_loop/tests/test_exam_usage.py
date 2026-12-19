"""评测运行预算区间的可恢复记账测试。"""
import tempfile
import unittest
from pathlib import Path
import json

from a3_teacher.exam_usage import ExamUsage


class ExamUsageTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / 'exam'

    def tearDown(self):
        self.tmp.cleanup()

    def test_active_interval_is_estimated_and_has_physical_gpu(self):
        usage = ExamUsage(self.root, exam_id='e1', node_id='n1', physical_gpus=[2, 3])
        token = usage.start(22000, 1, 1, started_at=100, pid=__import__('os').getpid())
        snapshot = usage.snapshot(now=160)
        self.assertEqual(snapshot['wall_seconds_confirmed'], 0)
        self.assertEqual(snapshot['wall_seconds_active_estimated'], 60)
        self.assertEqual(snapshot['gpu_seconds_active_estimated'], 120)
        usage.finish(token, finished_at=170, outcome='valid')
        snapshot = usage.snapshot(now=180)
        self.assertEqual(snapshot['wall_seconds_confirmed'], 70)
        self.assertEqual(snapshot['gpu_seconds_confirmed'], 140)
        self.assertEqual(snapshot['wall_seconds_active_estimated'], 0)

    def test_unclosed_interval_after_restart_excludes_waiting_and_is_uncertain(self):
        usage = ExamUsage(self.root, exam_id='e1', node_id='n1', physical_gpus=[0])
        usage.start(1, 1, 1, started_at=100, pid=99999)
        # 新实例模拟重启；上次记录的观测时刻为 120，重启后在 1000 查询。
        restarted = ExamUsage(self.root, exam_id='e1', node_id='n1', physical_gpus=[0])
        snapshot = restarted.snapshot(now=1000, recovered_at=120)
        self.assertEqual(snapshot['wall_seconds_uncertain'], 20)
        self.assertEqual(snapshot['wall_seconds_active_estimated'], 0)
        self.assertEqual(snapshot['gpu_seconds_uncertain'], 20)
        self.assertTrue(snapshot['uncertain'])

    def test_live_wait_records_progress_before_abrupt_parent_exit(self):
        import subprocess
        from unittest import mock
        from a3_teacher.exam import _wait_for_exam
        usage = ExamUsage(self.root, exam_id='e1', node_id='n1', physical_gpus=[0])
        with mock.patch('a3_teacher.exam_usage.time.time', return_value=100):
            token = usage.start(1, 1, 1, started_at=100)
        process = mock.Mock()
        process.wait.side_effect = [subprocess.TimeoutExpired('exam', 30), KeyboardInterrupt]
        with mock.patch('a3_teacher.exam.time.monotonic', side_effect=[0, 0, 30]), \
             mock.patch('a3_teacher.exam._now', return_value='1970-01-01T00:02:10+00:00'):
            with self.assertRaises(KeyboardInterrupt):
                _wait_for_exam(process, 600, usage, token)
        self.assertEqual(process.wait.call_args_list, [mock.call(timeout=30), mock.call(timeout=30)])
        snapshot = usage.snapshot(now=1000)
        self.assertTrue(snapshot['uncertain'])
        self.assertEqual(snapshot['wall_seconds_uncertain'], 30)
        self.assertEqual(snapshot['gpu_seconds_uncertain'], 30)

    def test_finish_is_idempotent(self):
        usage = ExamUsage(self.root, exam_id='e1', physical_gpus=[1])
        token = usage.start(3, 1, 1, started_at=10)
        usage.finish(token, finished_at=20, outcome='valid')
        usage.finish(token, finished_at=999, outcome='valid')
        self.assertEqual(usage.snapshot(now=1000)['wall_seconds_confirmed'], 10)

    def test_unknown_physical_gpu_does_not_invent_gpu_hours(self):
        usage = ExamUsage(self.root, exam_id='e1', physical_gpus=None)
        token = usage.start(3, 1, 1, started_at=10)
        snapshot = usage.snapshot(now=20)
        self.assertIsNone(snapshot['gpu_seconds_active_estimated'])
        usage.finish(token, finished_at=30, outcome='valid')
        self.assertIsNone(usage.snapshot(now=40)['gpu_seconds_confirmed'])

    def test_restart_same_token_is_blocked_when_old_process_unknown(self):
        usage = ExamUsage(self.root, exam_id='e1', physical_gpus=[0])
        token = usage.start(3, 1, 1, started_at=10, pid=999999)
        with self.assertRaisesRegex(RuntimeError, '状态未知|仍在运行'):
            usage.start(3, 1, 1, started_at=20, pid=999998)

    @unittest.skipIf(__import__('os').name == 'nt', 'ledger legacy fixture requires fcntl')
    def test_legacy_rows_merge_when_journal_exists_and_node_from_exam_started(self):
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / 'events.jsonl').write_text('', encoding='utf-8')
        from a3_teacher.ledger import Ledger
        with Ledger(self.root) as ledger:
            ledger.add('exam_started', exam_id='old', node_id='n1', model='m', task='2x5', profile='basic', seeds=[1], max_steps=10)
            ledger.add('seed_completed', exam_id='old', seed=1, repeat=1, attempt=1,
                       valid=True, success=False, steps=10,
                       started_at=100, finished_at=120, gpu='0')
        usage = ExamUsage(self.root / 'new_exam', exam_id='new', node_id='n1', physical_gpus=[0])
        usage.root.mkdir(parents=True, exist_ok=True)
        usage.start(2, 1, 1, started_at=200, pid=999999)
        from a3_teacher.exam_usage import read_node_exam_usage
        result = read_node_exam_usage(self.root, 'n1', now=210, recovered_at=205,
                                      legacy_exam_root=self.root)
        self.assertEqual({x['token'] for x in result['wall_intervals']}, {'legacy:old:1:1:1', 'new:2:1:1'})
        self.assertEqual(result['gpu_seconds_confirmed'], 20)

    @unittest.skipIf(__import__('os').name == 'nt', 'ledger legacy fixture requires fcntl')
    def test_legacy_gpu_zero_is_counted(self):
        self.root.mkdir(parents=True, exist_ok=True)
        from a3_teacher.ledger import Ledger
        with Ledger(self.root) as ledger:
            ledger.add('exam_started', exam_id='old', node_id='n1', model='m', task='2x5', profile='basic', seeds=[1], max_steps=10)
            ledger.add('seed_completed', exam_id='old', seed=1, repeat=1, attempt=1,
                       valid=True, success=False, steps=10, started_at=100, finished_at=120, gpu='0')
        result = ExamUsage(self.root, exam_id='old', node_id='n1').snapshot(now=200)
        self.assertEqual(result['gpu_seconds_confirmed'], 20)

    def test_legacy_exam_directory_is_readable_without_usage_journal(self):
        usage = ExamUsage(self.root, exam_id='old-exam')
        snapshot = usage.snapshot(now=100)
        self.assertEqual(snapshot['wall_seconds_confirmed'], 0)
        self.assertFalse(snapshot['uncertain'])


if __name__ == '__main__':
    unittest.main()
