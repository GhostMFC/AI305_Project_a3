"""WP4 节点状态和预算的最小跨模块回归。"""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
import unittest

from a3_teacher.contract import build_contract, create_contract
from a3_teacher.ledger import Ledger
from a3_teacher.loop import build_status
from a3_teacher.training_job import _budget


class CourseJobIntegrationTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / 'exp'
        self.root.mkdir()

        self.model = self.root / 'model'
        self.model.mkdir()
        (self.model / 'config.json').write_text('{}', encoding='utf-8')
        (self.model / 'a3_inference_manifest.json').write_text(
            '{"repo_id":"test/model"}', encoding='utf-8')

        self.manifest = self.root / 'manifest.json'
        self.manifest.write_text(json.dumps({
            'schema_version': 1,
            'manifest_id': 'integration',
            'episodes': [{'stage': 'S1-A', 'source': 'test',
                          'path': str(self.model), 'episode_count': 1,
                          'frame_count': 1}],
        }), encoding='utf-8')

        training = {
            'steps': 100,
            'seed': 1,
            'batch_size': 32,
            'lr': 5e-5,
            'warmup_steps': 0,
            'decay_steps': 100,
            'decay_lr': 5e-6,
            'replay_ratio': 0.0,
            'initial_checkpoint': str(self.model),
        }
        contract = build_contract(
            purpose='integration', parent_dir=self.model,
            budget={'wall_hours': 8}, training=training)
        contract.update(stage='S1-A', node_id='n1',
                        data_manifest=str(self.manifest))
        self.contract_path, self.contract = create_contract(
            self.root / 'contracts', contract)

        with Ledger(self.root) as ledger:
            ledger.add('experiment_registered', purpose='integration',
                       contract=self.contract['contract_id'],
                       contract_path=str(self.contract_path), node_id='n1')
            ledger.add('node_created', node_id='n1', stage='S1-A',
                       contract_id=self.contract['contract_id'], parent_node_id=None,
                       contract=str(self.contract_path),
                       data_manifest=str(self.manifest),
                       initial_checkpoint=str(self.model), budget={'wall_hours': 8},
                       best_checkpoint=None, metrics={}, old_group_metrics={},
                       budget_used={})

    def test_submission_event_without_job_record_requires_review(self):
        from a3_teacher.loop import resume
        from a3_teacher.training_job import recover
        with Ledger(self.root) as ledger:
            ledger.add('course_training_submitted', job_id='missing', node_id='n1',
                       contract_id=self.contract['contract_id'], command=['fixture'], pid=999999,
                       physical_gpus=[0], started_at='2026-12-11T12:00:00+00:00',
                       checkpoint_dir=str(self.root / 'missing'))
        self.assertEqual(resume(self.root)['status']['nodes'][0]['status'], 'needs_review')
        self.assertEqual(recover(self.root)['jobs'][0]['job_id'], 'missing')
        self.assertIn('作业记录不存在', recover(self.root)['jobs'][0]['review_required'])

    def test_completed_job_projects_to_waiting_evaluation(self):
        jobs = self.root / 'jobs'
        jobs.mkdir()
        job_id = '20261211_120000_001'
        checkpoint_root = self.root / 'checkpoints' / 'n1' / job_id
        pretrained = checkpoint_root / 'checkpoints' / '000100' / 'pretrained_model'
        pretrained.mkdir(parents=True)
        (pretrained / 'config.json').write_text('{}', encoding='utf-8')
        (pretrained / 'model.safetensors').write_bytes(b'fixture')
        (checkpoint_root / 'training_receipt.json').write_text(json.dumps({
            'status': 'complete', 'checkpoint': str(pretrained),
            'training_recipe': {'phase_weights': self.contract['training']['phase_weights'], 'phase_window': 32},
            'stats_verified': True, 'strict_checkpoint_load': True}), encoding='utf-8')
        with Ledger(self.root) as ledger:
            ledger.add('course_training_submitted', job_id=job_id, node_id='n1',
                       contract_id=self.contract['contract_id'], command=['fixture'], pid=999999,
                       physical_gpus=[0], started_at='2026-12-11T12:00:00+00:00',
                       checkpoint_dir=str(checkpoint_root))
            ledger.add('node_started', job_id=job_id, node_id='n1', attempt=1,
                       command=['fixture'], pid=999999, gpu='0', render='egl',
                       started_at='2026-12-11T12:00:00+00:00')
            ledger.add('course_training_completed', job_id=job_id, node_id='n1',
                       checkpoint=str(checkpoint_root), completed_at=1765454460.0,
                       wall_seconds=60, gpu_hours=1 / 60)
        (jobs / f'{job_id}.json').write_text(json.dumps({
            'schema_version': 1,
            'job_id': job_id,
            'node_id': 'n1',
            'contract_id': self.contract['contract_id'],
            'contract_path': str(self.contract_path),
            'argv': ['fixture'], 'pid': 999999, 'ended_at': 1765454460.0,
            'status': 'completed',
            'started_at': '2026-12-11T12:00:00+00:00',
            'running_since': None,
            'wall_intervals': [[1765454400.0, 1765454460.0]],
            'gpu_count': 1,
            'gpu_hours': 1 / 60,
            'wall_hours_limit': 8,
            'checkpoint_dir': str(checkpoint_root),
        }), encoding='utf-8')

        before = {path: (path.read_bytes(), path.stat().st_mtime_ns)
                  for path in self.root.rglob('*') if path.is_file()}
        node = build_status(
            self.root, contract_id=self.contract['contract_id'])['nodes'][0]

        self.assertEqual(node['status'], 'waiting_evaluation')
        self.assertEqual([job['job_id'] for job in node['training_jobs']], [job_id])
        self.assertAlmostEqual(node['budget_used']['wall_hours'], 1 / 60)
        self.assertAlmostEqual(node['budget_used']['gpu_hours'], 1 / 60)
        self.assertEqual(before, {path: (path.read_bytes(), path.stat().st_mtime_ns)
                                  for path in self.root.rglob('*') if path.is_file()})
        from a3_teacher.loop import resume
        from a3_teacher.training_job import recover
        for artifact in (checkpoint_root / 'training_receipt.json', pretrained / 'model.safetensors'):
            with self.subTest(artifact=artifact.name):
                saved = self.root / 'saved-artifact'
                original_stat = artifact.parent.stat()
                artifact.rename(saved)
                os.utime(artifact.parent, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
                try:
                    from a3_teacher.ledger import LedgerCorrupt
                    try:
                        recovered = recover(self.root)
                    except LedgerCorrupt:
                        # 部分文件系统移除目录项时同时改变目录大小。
                        with self.assertRaises(LedgerCorrupt):
                            resume(self.root)
                    else:
                        self.assertIn('完成回执或检查点', recovered['jobs'][0]['review_required'])
                        plan = resume(self.root)
                        self.assertEqual(plan['status']['nodes'][0]['status'], 'needs_review')
                        self.assertFalse(plan['training_started'])
                finally:
                    saved.rename(artifact)
                    os.utime(artifact.parent, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
        from a3_teacher.training_job import JobError, _continuation
        state = pretrained.parent / 'training_state'
        state.mkdir()
        (state / 'training_step.json').write_text('{"step":100}')
        for name in ('optimizer_param_groups.json', 'optimizer_state.safetensors',
                     'scheduler_state.json', 'rng_state.safetensors'):
            (state / name).write_text('fixture')
        (pretrained / 'train_config.json').write_text('{}')
        job_path = jobs / f'{job_id}.json'
        completed_job = json.loads(job_path.read_text()) | {'attempt': 1}
        with self.assertRaisesRegex(JobError, '显式 continue'):
            _continuation(self.root, completed_job, 'missing')
        with Ledger(self.root) as ledger:
            evaluation = ledger.add('node_evaluated', node_id='n1', step=100,
                                    checkpoint=str(pretrained), panel='small', attempt=1,
                                    metrics={}, old_group_metrics={}, valid=True)
            ledger.add('loop_decision', decision_id='continue-1', node_id='n1', action='continue',
                       contract_check=True, evidence={'job_id': job_id, 'evaluation_seq': evaluation['seq']})
        self.assertEqual(_continuation(self.root, completed_job, 'continue-1'), (pretrained, 100))
        with Ledger(self.root) as ledger:
            ledger.add('course_training_submitted', job_id='next', node_id='n1',
                       contract_id=self.contract['contract_id'], command=['fixture'], pid=999997,
                       physical_gpus=[0], started_at='2026-12-11T12:02:00+00:00',
                       checkpoint_dir=str(self.root / 'next'), decision_id='continue-1')
        with self.assertRaisesRegex(JobError, '继续决策已登记作业'):
            _continuation(self.root, completed_job, 'continue-1')
        self.assertEqual(_continuation(self.root, completed_job, 'continue-1', current_job_id='next'),
                         (pretrained, 100))
        with Ledger(self.root) as ledger:
            ledger.add('node_evaluated', node_id='n1', step=100, checkpoint=str(pretrained),
                       panel='confirmation', attempt=1, metrics={}, old_group_metrics={}, valid=True)
        with self.assertRaisesRegex(JobError, '已有更新的有效评测'):
            _continuation(self.root, completed_job, 'continue-1', current_job_id='next')
        record = json.loads(job_path.read_text(encoding='utf-8'))
        record.update(status='running', pid=99999999, pid_identity='not-a-process',
                      running_since=1, last_seen_at=61)
        job_path.write_text(json.dumps(record), encoding='utf-8')
        node = build_status(self.root)['nodes'][0]
        self.assertEqual(node['status'], 'needs_review')
        self.assertIn('启动事件', node['blocker'])
        self.assertTrue(node['budget_used']['uncertain'])
        self.assertNotIn('n1', build_status(self.root)['frontier'])

    def test_exam_iso_interval_unions_with_training_epoch_interval(self):
        jobs = self.root / 'jobs'
        jobs.mkdir()
        training_start = datetime(2026, 12, 11, 12, 0, tzinfo=timezone.utc).timestamp()
        training_stop = datetime(2026, 12, 11, 12, 30, tzinfo=timezone.utc).timestamp()
        (jobs / '20261211_120000_001.json').write_text(json.dumps({
            'schema_version': 1,
            'job_id': '20261211_120000_001',
            'node_id': 'n1',
            'status': 'completed',
            'started_at': '2026-12-11T12:00:00+00:00',
            'running_since': None,
            'wall_intervals': [[training_start, training_stop]],
            'gpu_count': 2,
            'gpu_hours': 1.0,
            'wall_hours_limit': 8,
            'checkpoint_dir': str(self.root / 'checkpoint'),
        }), encoding='utf-8')

        with Ledger(self.root) as ledger:
            ledger.add('exam_started', exam_id='exam-1', model=str(self.model),
                       node_id='n1', started_at='2026-12-11T12:20:00+00:00',
                       task='2x5', profile='basic', seeds=[1], max_steps=6000)
            ledger.add('seed_completed', exam_id='exam-1', seed=1, repeat=1,
                       attempt=1, node_id='n1', valid=True, success=True, steps=10,
                       started_at='2026-12-11T12:20:00+00:00',
                       finished_at='2026-12-11T12:40:00+00:00', gpu='2')

        wall_hours, gpu_hours = _budget(self.root, 'n1')

        # 训练和评测重叠的十分钟只计一次。
        self.assertAlmostEqual(wall_hours, 40 / 60)
        # 训练双卡半小时，加评测单卡二十分钟。
        self.assertAlmostEqual(gpu_hours, 1 + 20 / 60)


if __name__ == '__main__':
    unittest.main()
