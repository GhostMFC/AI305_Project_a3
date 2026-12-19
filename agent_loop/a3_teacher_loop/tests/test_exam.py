"""考试包装：命令参数、续跑跳过、无效回合分类。"""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from a3_teacher.contract import build_contract, create_contract
from a3_teacher.exam import ExamSpec, _classify, build_command, main as exam_main, run_exam


class ExamTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def _spec(self, seeds):
        return ExamSpec(exam_id='e1', model='models/parent', task='2x5',
                        profile='basic', seeds=seeds, max_steps=6000,
                        output_root=self.root / 'exam', repo_root=self.root,
                        python='python', dataset_root='datasets/x')

    def test_command_has_required_flags(self):
        spec = self._spec([22000])
        command = build_command(spec, 22000, self.root / 'r.json', self.root / 'd')
        joined = ' '.join(command)
        for token in ('--protocol course-v1', '--n-action-steps 50',
                      '--num-steps 25', '--inference-seed 22000',
                      '--diagnostic-dir', '--seed-start 22000'):
            self.assertIn(token, joined)

    def test_fixed_inference_seed(self):
        spec = self._spec([22000])
        spec.inference_seed = 1000
        command = build_command(spec, 22000, self.root / 'r.json', self.root / 'd')
        self.assertIn('--inference-seed 1000', ' '.join(command))

    def test_dry_run_skips_valid_and_plans_rest(self):
        exam_dir = self.root / 'exam'
        exam_dir.mkdir()
        (exam_dir / 'per_seed.jsonl').write_text(json.dumps(
            {'seed': 22000, 'valid': True, 'success': True, 'steps': 400}) + '\n')
        result = run_exam(self._spec([22000, 22001]), dry_run=True)
        self.assertEqual(result['plan'][0]['action'], 'skip')
        self.assertEqual(result['plan'][1]['action'], 'run')

    def test_invalid_then_retry_recorded(self):
        # 模拟一次失败进程，验证无效记录会落盘且不中断。
        spec = self._spec([22000])
        spec.retries = 0
        failure = mock.Mock(pid=123, wait=mock.Mock(return_value=1))
        with mock.patch('a3_teacher.exam.subprocess.Popen', return_value=failure):
            result = run_exam(spec)
        self.assertEqual(result['summary']['invalid'], 1)
        self.assertEqual(result['summary']['valid'], 0)
        rows = [json.loads(line) for line in
                (self.root / 'exam' / 'per_seed.jsonl').read_text(encoding='utf-8').splitlines()]
        self.assertFalse(rows[0]['valid'])

    def _fake_evaluator(self, *, omit_camera=False):
        def start(command, **kwargs):
            seed = int(command[command.index('--seed-start') + 1])
            report = Path(command[command.index('--output') + 1])
            episode = {'seed': seed, 'success': False, 'steps': 6000, 'cookies_in_target': 4}
            report.write_text(json.dumps({'episodes': [episode]}), encoding='utf-8')
            if '--diagnostic-dir' in command:
                root = Path(command[command.index('--diagnostic-dir') + 1])
                directory = root / f'seed_{seed}'
                directory.mkdir(parents=True)
                (root / 'manifest.json').write_text('{}', encoding='utf-8')
                (directory / 'result.json').write_text(json.dumps(episode), encoding='utf-8')
                (directory / 'success_diagnostics.json').write_text('{"steps": 6000}', encoding='utf-8')
                for name in ('trace.jsonl', 'front.mp4', 'left_wrist.mp4', 'right_wrist.mp4'):
                    if not omit_camera or name != 'right_wrist.mp4':
                        (directory / name).write_bytes(b'placeholder test artifact')
            if command[2] == 'a3_teacher.training_precision':
                kwargs['stdout'].write('{"evaluation_precision":{"autocast":"no"}}\n')
                self.assertIn(str(Path(__file__).resolve().parents[1]), kwargs['env']['PYTHONPATH'])
            return mock.Mock(pid=123, wait=mock.Mock(return_value=0))
        return start

    def test_explicit_selected_mode_validates_only_requested_repeat(self):
        spec = self._spec([22000, 22001])
        spec.repeats = 2
        spec.diagnostic_mode = 'selected'
        spec.diagnostic_selection = ((22000, 2),)
        with mock.patch('a3_teacher.exam.subprocess.Popen', side_effect=self._fake_evaluator()) as start:
            result = run_exam(spec)
            self.assertEqual(start.call_count, 4)
            self.assertEqual([row['diagnostic_recorded'] for row in result['rows']],
                             [False, True, False, False])
            self.assertEqual(result['summary']['valid'], 4)
            start.reset_mock()
            run_exam(spec)
            start.assert_not_called()
        spec.diagnostic_mode = 'off'
        spec.diagnostic_selection = ()
        with self.assertRaisesRegex(RuntimeError, '诊断请求不一致'):
            run_exam(spec, dry_run=True)

    def test_new_mode_retries_without_overwriting_and_verifies_resume(self):
        spec = self._spec([22000])
        spec.retries = 0
        spec.diagnostic_mode = 'all'
        attempted = spec.output_root / 'seed_22000' / 'benchmark_attempt1.json'
        attempted.parent.mkdir(parents=True)
        attempted.write_text('orphan from interrupted attempt', encoding='utf-8')
        with mock.patch('a3_teacher.exam.subprocess.Popen', side_effect=self._fake_evaluator(omit_camera=True)):
            first = run_exam(spec)['rows'][0]
        self.assertFalse(first['valid'])
        self.assertEqual(first['attempt'], 2)
        self.assertIn('right_wrist.mp4', first['validity_reason'])
        with mock.patch('a3_teacher.exam.subprocess.Popen', side_effect=self._fake_evaluator()):
            second = run_exam(spec)['rows'][0]
        self.assertEqual(attempted.read_text(encoding='utf-8'), 'orphan from interrupted attempt')
        self.assertTrue(second['valid'])
        self.assertEqual(second['attempt'], 3)
        self.assertTrue((spec.output_root / first['diagnostic_dir']).is_dir())
        (spec.output_root / second['report']).unlink()
        with self.assertRaisesRegex(RuntimeError, '产物缺失'):
            run_exam(spec, dry_run=True)

    def test_marked_checkpoint_uses_precision_wrapper_and_records_evidence(self):
        spec = self._spec([22000])
        spec.diagnostic_mode = 'off'
        model = self.root / 'marked'
        model.mkdir()
        spec.model = str(model)
        (model / 'a3_training_precision.json').write_text('{}', encoding='utf-8')
        with mock.patch('a3_teacher.exam.subprocess.Popen', side_effect=self._fake_evaluator()) as start:
            result = run_exam(spec)
        self.assertEqual(start.call_args.args[0][2], 'a3_teacher.training_precision')
        self.assertEqual(result['rows'][0]['evaluation_precision'], {'autocast': 'no'})
        self.assertTrue(result['rows'][0]['valid'])

    def test_unknown_prior_attempt_blocks_resume(self):
        from a3_teacher.exam_usage import ExamUsage

        spec = self._spec([22000])
        spec.diagnostic_mode = 'off'
        usage = ExamUsage(spec.output_root, exam_id=spec.exam_id)
        usage.start(22000, 1, 1)
        with mock.patch('a3_teacher.exam.subprocess.Popen') as start:
            with self.assertRaisesRegex(RuntimeError, '状态未知'):
                run_exam(spec)
        start.assert_not_called()

    def test_1500_course_screen_cannot_pass_through_exam(self):
        spec = self._spec([22000])
        spec.max_steps = 1500
        with mock.patch('a3_teacher.exam.subprocess.Popen') as start:
            with self.assertRaisesRegex(ValueError, '只可准备请求'):
                run_exam(spec)
        start.assert_not_called()
        self.assertFalse(spec.output_root.exists())

    def test_repeat_command_uses_next_inference_seed(self):
        spec = self._spec([22000])
        spec.inference_seed = 1000
        spec.repeats = 2
        command = build_command(spec, 22000, self.root / 'r.json',
                                self.root / 'd', repeat=2)
        self.assertIn('--inference-seed 1001', ' '.join(command))

    def test_episode_seed_repeat_derived(self):
        spec = self._spec([22000])
        spec.repeats = 2
        command = build_command(spec, 22000, self.root / 'r.json',
                                self.root / 'd', repeat=2)
        self.assertIn('--inference-seed 1022000', ' '.join(command))

    def test_dry_run_plans_two_repeats(self):
        spec = self._spec([22000])
        spec.repeats = 2
        result = run_exam(spec, dry_run=True)
        self.assertEqual([item['repeat'] for item in result['plan']], [1, 2])
        self.assertTrue(all(item['action'] == 'run' for item in result['plan']))

    def test_strict_check_failure_aborts(self):
        spec = self._spec([22000])
        spec.strict_check = True
        with mock.patch('a3_teacher.exam.strict_check_model',
                        return_value={'checked': True, 'ok': False,
                                      'error': 'missing key'}):
            with self.assertRaises(RuntimeError):
                run_exam(spec)

    def test_strict_unknown_aborts(self):
        spec = self._spec([22000])
        spec.strict_check = True
        with mock.patch('a3_teacher.exam.strict_check_model',
                        return_value={'checked': False, 'ok': None}):
            with self.assertRaises(RuntimeError):
                run_exam(spec)

    def test_safety_termination_is_valid_non_success(self):
        report = self.root / 'safety.json'
        report.write_text(json.dumps({'episodes': [{'seed': 2, 'success': False,
            'steps': 120, 'failure_reason': 'environment_safety_terminated'}]}))
        valid, episode, reason, safety = _classify(0, report, 2, '', 6000)
        self.assertTrue(valid)
        self.assertTrue(safety)
        self.assertIsNone(reason)

    def test_normal_early_failure_is_invalid(self):
        report = self.root / 'early.json'
        report.write_text(json.dumps({'episodes': [{'seed': 2, 'success': False,
            'steps': 120, 'failure_reason': 'policy_failed'}]}))
        valid, _, reason, safety = _classify(0, report, 2, '', 6000)
        self.assertFalse(valid)
        self.assertFalse(safety)
        self.assertIn('提前结束', reason)

    def test_seed_ledger_mismatch_is_not_silently_repaired(self):
        from a3_teacher.exam import _reconcile_seed_ledger

        class FakeLedger:
            def find(self, event, **fields):
                return []

        rows = [{'exam_id': 'e1', 'seed': 1, 'repeat': 1, 'attempt': 1,
                 'valid': True, 'success': True}]
        with self.assertRaisesRegex(RuntimeError, 'needs_review|不一致'):
            _reconcile_seed_ledger(rows, FakeLedger(), 'e1')

    def test_crash_window_recovers_complete_seed_record_once(self):
        from a3_teacher.exam import _reconcile_seed_ledger

        class FakeLedger:
            root = self.root

            def __init__(self):
                self.events = []

            def find(self, event, **fields):
                return [row for row in self.events if row['event'] == event
                        and all(row.get(key) == value for key, value in fields.items())]

            def add(self, event, **fields):
                row = {'event': event, **fields}
                self.events.append(row)
                return row

        report = self.root / 'report.json'
        report.write_text('{}', encoding='utf-8')
        record = {'exam_id': 'e1', 'seed': 22000, 'repeat': 2, 'attempt': 1,
                  'valid': True, 'success': False, 'steps': 6000,
                  'report': 'report.json'}
        ledger = FakeLedger()
        _reconcile_seed_ledger([record], ledger, 'e1')
        self.assertEqual(len(ledger.events), 1)
        self.assertTrue(ledger.events[0]['recovered_from_per_seed'])
        _reconcile_seed_ledger([record], ledger, 'e1')
        self.assertEqual(len(ledger.events), 1)

    def test_crash_window_without_report_requires_review(self):
        from a3_teacher.exam import _reconcile_seed_ledger

        class FakeLedger:
            root = self.root
            def find(self, event, **fields): return []
            def add(self, event, **fields): self.fail('不完整证据不得自动补账')

        record = {'exam_id': 'e1', 'seed': 22000, 'repeat': 1, 'attempt': 1,
                  'valid': True, 'success': True, 'steps': 400, 'report': 'missing.json'}
        with self.assertRaisesRegex(RuntimeError, '证据不完整'):
            _reconcile_seed_ledger([record], FakeLedger(), 'e1')

    def test_ledger_only_seed_blocks_recovery(self):
        from a3_teacher.exam import _reconcile_seed_ledger

        class FakeLedger:
            def find(self, event, **fields):
                return [{'seed': 1, 'repeat': 1, 'attempt': 1, 'valid': True,
                         'success': True}] if event == 'seed_completed' else []

        with self.assertRaisesRegex(RuntimeError, 'per_seed 缺失'):
            _reconcile_seed_ledger([], FakeLedger(), 'e1')

    def test_contract_rejects_wrong_max_steps(self):
        model = self.root / 'model'
        model.mkdir()
        (model / 'config.json').write_text('{"type":"smolvla"}')
        (model / 'model.safetensors').write_bytes(b'x')
        contract = build_contract(purpose='test', parent_dir=model)
        contract_path, _ = create_contract(self.root / 'contracts', contract)
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            exam_main(['--exam-id', 'e1', '--model', str(model),
                       '--task', '2x5', '--profile', 'basic',
                       '--seeds', '22000', '--repeats', '2',
                       '--max-steps', '500',
                       '--output-root', str(self.root / 'exam2'),
                       '--repo-root', str(self.root),
                       '--dataset-root', 'datasets/x',
                       '--contract', str(contract_path),
                       '--inference-seed', 'episode_seed', '--dry-run'])


if __name__ == '__main__':
    unittest.main()
