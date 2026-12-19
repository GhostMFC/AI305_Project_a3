import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from a3_teacher.development_gate import plan
from a3_teacher.development_screen import main as screen_main, run_screen


def gate_payload():
    return {
        'protocol': {
            'contract_id': 'frozen-screen-1',
            'panel_id': 'dev1500-2seed',
            'code_version': '20261212',
            'scene_version': 'course-v1',
            'dataset_id': 'a3-cookie-multi-tasks',
            'effective_precision': 'fp32',
            'device': 'cuda',
            'render': 'egl',
            'seeds': [22000, 22001],
            'n_action_steps': 50,
            'num_steps': 25,
            'inference_seed': 'episode_seed',
            'diagnostic_mode': 'selected',
            'diagnostic_selection': [[22000, 1]],
        },
        'parent': {'checkpoint_id': 'parent-40k', 'processor_id': 'proc-parent'},
        'candidate': {'checkpoint_id': 's1a-step2500', 'processor_id': 'proc-parent'},
    }


class DevelopmentScreenTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.parent_model = self.root / 'parent_model'
        self.parent_model.mkdir()
        (self.parent_model / 'config.json').write_text('{"type": "smolvla"}', encoding='utf-8')
        (self.parent_model / 'model.safetensors').write_bytes(b'parent')
        self.cand_model = self.root / 'cand_model'
        self.cand_model.mkdir()
        (self.cand_model / 'config.json').write_text('{"type": "smolvla"}', encoding='utf-8')
        (self.cand_model / 'model.safetensors').write_bytes(b'cand')
        (self.cand_model / 'a3_training_precision.json').write_text(
            '{"schema_version": 1, "fp32_expert": true}', encoding='utf-8')

    def tearDown(self):
        self.temp.cleanup()

    def test_dry_run_and_precision_policy_guard(self):
        data = gate_payload()
        parent_out = self.root / 'parent_screen'
        cand_out = self.root / 'cand_screen'
        parent_plan = run_screen(
            data['protocol'], data['parent'], model=str(self.parent_model),
            output_root=parent_out, repo_root=self.root, dataset_root='ds',
            role='parent', parallel_jobs=2, dry_run=True)
        self.assertFalse(parent_out.exists())
        self.assertEqual(parent_plan['identity']['screen']['workers'], 1)
        self.assertEqual(parent_plan['plan'][0]['command'][2],
                         'a3_dual_arm_sim.workflows.benchmark_cookie_batch_cli')

        # 候选在 effective_precision=fp32 下若缺少 FP32 标记必须拒绝。
        with self.assertRaisesRegex(ValueError, 'FP32'):
            run_screen(data['protocol'], data['candidate'], model=str(self.parent_model),
                       output_root=cand_out, repo_root=self.root, dataset_root='ds',
                       role='candidate', dry_run=True)

        cand_plan = run_screen(
            data['protocol'], data['candidate'], model=str(self.cand_model),
            output_root=cand_out, repo_root=self.root, dataset_root='ds',
            role='candidate', parallel_jobs=2, dry_run=True)
        self.assertEqual(cand_plan['plan'][0]['command'][2], 'a3_teacher.training_precision')

    def test_parallel_execution_resume_and_gate_compatibility(self):
        data = gate_payload()
        gate_path = self.root / 'gate_input.json'
        gate_path.write_text(json.dumps(data), encoding='utf-8')

        def fake_runner(cookies_by_role):
            def _fake_run_one(spec, seed, attempt, repeat=1, usage=None):
                exam_dir = Path(spec.output_root)
                seed_dir = exam_dir / (f'seed_{seed}' if repeat == 1 else f'seed_{seed}_repeat{repeat}')
                seed_dir.mkdir(parents=True, exist_ok=True)
                report_path = seed_dir / f'benchmark_attempt{attempt}.json'
                log_path = seed_dir / f'log_attempt{attempt}.txt'
                diag_dir = seed_dir / f'diagnostic_attempt{attempt}'
                cookies = cookies_by_role(seed, repeat, attempt)
                success = cookies == 10
                steps = 480 if success else 1500
                episode = {'seed': seed, 'steps': steps, 'success': success,
                           'cookies_in_target': cookies, 'wall_seconds': 1.5}
                report_path.write_text(json.dumps({'episodes': [episode]}), encoding='utf-8')
                log_path.write_text('ok\n', encoding='utf-8')
                recorded = (seed, repeat) == (22000, 1)
                if recorded:
                    ep_diag = diag_dir / f'seed_{seed}'
                    ep_diag.mkdir(parents=True, exist_ok=True)
                    (diag_dir / 'manifest.json').write_text('{}', encoding='utf-8')
                    (ep_diag / 'result.json').write_text(json.dumps(episode), encoding='utf-8')
                    (ep_diag / 'success_diagnostics.json').write_text(json.dumps({'steps': steps}), encoding='utf-8')
                    for name in ('trace.jsonl', 'front.mp4', 'left_wrist.mp4', 'right_wrist.mp4'):
                        (ep_diag / name).write_bytes(b'data')
                return {
                    'seed': seed, 'repeat': repeat, 'attempt': attempt, 'valid': True,
                    'validity_reason': None, 'safety_termination': False,
                    'success': success, 'cookies_in_target': cookies, 'steps': steps,
                    'inference_seed': seed + (repeat - 1) * 1000000,
                    'diagnostic_recorded': recorded, 'diagnostic_mode': 'selected',
                    'diagnostic_dir': str(diag_dir.relative_to(exam_dir)) if recorded else None,
                    'report': str(report_path.relative_to(exam_dir)),
                    'log': str(log_path.relative_to(exam_dir)),
                }
            return _fake_run_one

        parent_cache_path = self.root / 'parent_cache.json'
        cand_cache_path = self.root / 'cand_cache.json'
        with mock.patch('a3_teacher.development_screen.strict_check_model',
                        return_value={'checked': True, 'ok': True}), \
             mock.patch('a3_teacher.development_screen._run_one',
                        side_effect=fake_runner(lambda *_: 4)):
            with contextlib.redirect_stdout(io.StringIO()):
                screen_main([
                    '--gate-input', str(gate_path), '--role', 'parent',
                    '--model', str(self.parent_model),
                    '--output-root', str(self.root / 'run_parent'),
                    '--cache-output', str(parent_cache_path),
                    '--repo-root', str(self.root), '--dataset-root', 'ds',
                    '--parallel-jobs', '2',
                ])

        calls = []
        def cand_cookies(seed, repeat, attempt):
            calls.append((seed, repeat, attempt))
            return 10 if (seed, repeat) == (22000, 1) else 6

        with mock.patch('a3_teacher.development_screen.strict_check_model',
                        return_value={'checked': True, 'ok': True}), \
             mock.patch('a3_teacher.development_screen._run_one',
                        side_effect=fake_runner(cand_cookies)):
            with contextlib.redirect_stdout(io.StringIO()):
                screen_main([
                    '--gate-input', str(gate_path), '--role', 'candidate',
                    '--model', str(self.cand_model),
                    '--output-root', str(self.root / 'run_cand'),
                    '--cache-output', str(cand_cache_path),
                    '--repo-root', str(self.root), '--dataset-root', 'ds',
                    '--parallel-jobs', '2',
                ])
            self.assertEqual(len(calls), 4)
            # 重复运行已完成目录应跳过全部有效回合，不产生额外 attempt。
            with contextlib.redirect_stdout(io.StringIO()):
                screen_main([
                    '--gate-input', str(gate_path), '--role', 'candidate',
                    '--model', str(self.cand_model),
                    '--output-root', str(self.root / 'run_cand'),
                    '--cache-output', str(cand_cache_path),
                    '--repo-root', str(self.root), '--dataset-root', 'ds',
                ])
            self.assertEqual(len(calls), 4)

        self.assertFalse((self.root / 'run_cand' / 'ledger.jsonl').exists())
        data['parent_cache'] = json.loads(parent_cache_path.read_text(encoding='utf-8'))
        data['candidate_cache'] = json.loads(cand_cache_path.read_text(encoding='utf-8'))
        gate_result = plan(data)
        self.assertEqual(gate_result['decision'], 'prepare_full_development_review')
        self.assertEqual(gate_result['short_metrics']['parent']['clipped_target_count_sum'], 16)
        self.assertEqual(gate_result['short_metrics']['candidate']['clipped_target_count_sum'], 28)

    def test_skips_interrupted_attempt_files(self):
        data = gate_payload()
        out = self.root / 'interrupted'
        (out / 'seed_22000').mkdir(parents=True)
        (out / 'seed_22000/log_attempt1.txt').touch()
        result = run_screen(data['protocol'], data['parent'], model=str(self.parent_model),
                            output_root=out, repo_root=self.root, dataset_root='ds',
                            role='parent', dry_run=True)
        self.assertEqual([r['attempt'] for r in result['plan']], [2, 1, 1, 1])

    def test_rejects_inconsistent_report_before_export_and_resume(self):
        data = gate_payload()
        data['protocol'].update(seeds=[22000], diagnostic_mode='off', diagnostic_selection=[])
        out = self.root / 'inconsistent'

        def runner(spec, seed, attempt, repeat, usage):
            folder = out / ('seed_22000' if repeat == 1 else 'seed_22000_repeat2')
            folder.mkdir()
            path = folder / 'benchmark_attempt1.json'
            episode = dict(seed=seed, steps=1500, success=False, cookies_in_target=4)
            path.write_text(json.dumps({'episodes': [episode]}), encoding='utf-8')
            return dict(episode, repeat=repeat, attempt=attempt, valid=True, safety_termination=False,
                        report=str(path.relative_to(out)), diagnostic_recorded=False,
                        inference_seed=seed + (repeat - 1) * 1000000, cookies_in_target=6)

        with mock.patch('a3_teacher.development_screen._run_one', side_effect=runner) as call:
            for dry in (False, True):
                with self.assertRaisesRegex(RuntimeError, '报告文件复核失败'):
                    run_screen(data['protocol'], data['parent'], model=str(self.parent_model),
                               output_root=out, repo_root=self.root, dataset_root='ds',
                               role='parent', strict_check=False, dry_run=dry)
            self.assertEqual(call.call_count, 2)
        self.assertFalse((out / 'screen_cache.json').exists())

    def test_rejects_formal_exam_directory_reuse(self):
        exam_dir = self.root / 'formal_exam'
        exam_dir.mkdir()
        (exam_dir / 'ledger.jsonl').write_text('{}\n', encoding='utf-8')
        data = gate_payload()
        with self.assertRaisesRegex(RuntimeError, '独立目录'):
            run_screen(data['protocol'], data['parent'], model=str(self.parent_model),
                       output_root=exam_dir, repo_root=self.root, dataset_root='ds',
                       role='parent', dry_run=True)


if __name__ == '__main__':
    unittest.main()
