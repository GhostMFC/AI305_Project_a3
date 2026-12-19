"""WP4 作业生命周期、合同闸门与预算的 CPU 定向测试。"""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

from a3_teacher.contract import build_contract, create_contract
from a3_teacher.ledger import Ledger
from a3_teacher.training_job import (JobError, _alive, _budget, _interval_union,
                                     _pid_identity, recover, read_node_jobs, status, stop, submit)


class FakeProcess:
    pid = 908172


class TrainingJobTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name) / 'exp'
        self.root.mkdir()
        self.cwd = self.root / 'work'
        self.cwd.mkdir()
        dataset = self.root / 'a3-cookie-multi-tasks'
        meta = dataset / 'meta'
        meta.mkdir(parents=True)
        self.data_info = meta / 'info.json'
        self.data_info.write_text('{}')
        stat = self.data_info.stat()
        (self.root / 'manifest.json').write_text(json.dumps({'schema_version': 1,
            'manifest_id': 'm1', 'episodes': [{'stage': 'S1-A', 'source': 'a3-cookie-multi-tasks',
            'path': str(dataset), 'episode_count': 845, 'frame_count': 459177,
            'metadata_snapshot': {'meta/info.json': {'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns}}}]}))
        self.model = self.root / 'model'
        self.model.mkdir()
        (self.model / 'config.json').write_text('{}')
        (self.model / 'a3_inference_manifest.json').write_text('{"repo_id":"test"}')
        course_training = {'steps': 1000, 'seed': 7, 'batch_size': 32, 'lr': 5e-5,
            'warmup_steps': 10, 'decay_steps': 1000, 'decay_lr': 5e-6,
            'replay_ratio': 0.0, 'initial_checkpoint': str(self.model)}
        contract = build_contract(purpose='job test', parent_dir=self.model,
                                  training=course_training)
        contract.update(stage='S1-A', node_id='n1', data_manifest='manifest.json')
        contract['budget']['wall_hours'] = 8
        contract['data_manifest'] = str(self.root / 'manifest.json')
        contract['training']['initial_checkpoint'] = str(self.model)
        self.contract_path, contract = create_contract(self.root / 'contracts', contract)
        self.contract_id = contract['contract_id']
        rows = [
            {'schema_version': 1, 'seq': 1, 'time': 'now', 'experiment_id': self.root.name,
             'event': 'experiment_registered', 'purpose': 'job test', 'contract': self.contract_id,
             'contract_path': str(self.contract_path)},
            {'schema_version': 1, 'seq': 2, 'time': 'now', 'experiment_id': self.root.name,
             'event': 'node_created', 'node_id': 'n1', 'stage': 'S1-A',
             'contract_id': self.contract_id, 'parent_node_id': None,
             'contract': str(self.contract_path), 'data_manifest': 'manifest.json',
             'initial_checkpoint': 'model', 'best_checkpoint': None, 'metrics': {},
             'old_group_metrics': {}, 'budget': {'wall_hours': 8}, 'budget_used': {}},
        ]
        from a3_teacher.ledger import Ledger
        (self.root / 'events.jsonl').unlink(missing_ok=True)
        with Ledger(self.root) as ledger:
            ledger.add('experiment_registered', purpose='job test', contract=self.contract_id,
                       contract_path=str(self.contract_path))
            ledger.add('node_created', node_id='n1', stage='S1-A', contract_id=self.contract_id,
                parent_node_id=None, contract=str(self.contract_path), data_manifest='manifest.json',
                initial_checkpoint='model', best_checkpoint=None, metrics={}, old_group_metrics={},
                budget={'wall_hours': 8}, budget_used={})

    def test_bounded_intervals(self):
        from a3_teacher.contract import ContractError, load_contract, validate_course_training
        from a3_teacher.training_job import _training_argv
        contract = load_contract(self.contract_path)
        training = contract['training']
        training.update(steps=20000, decay_steps=20000, interval_steps=2500, save_freq=2500)
        validate_course_training(contract)
        def command(step):
            return _training_argv(contract, manifest=self.root / 'manifest.json', checkpoint=self.model,
                                  output=self.root / 'checkpoints/n1/job', resume_step=step)
        for step in range(0, 20000, 2500):
            args = command(step)
            self.assertEqual(args[args.index('--steps') + 1], '2500')
            self.assertEqual(args[args.index('--decay-steps') + 1], '20000')
        for step in (-1, 2499, 20000, 22500):
            with self.assertRaises(JobError):
                command(step)
        for interval in (True, 0, 3000, 20001):
            training['interval_steps'] = interval
            with self.assertRaises(ContractError):
                validate_course_training(contract)

    def tearDown(self):
        self.temp.cleanup()

    def launch(self, **kwargs):
        kwargs.pop('argv', None)
        physical_gpus = kwargs.pop('physical_gpus', [2])
        gpu_query = kwargs.pop('gpu_query', lambda *a, **k: type('Result', (), {
            'stdout': '2, 0, 24576, 0'})())
        return submit(self.root, contract_path=self.contract_path, node_id='n1',
            cwd=self.cwd, physical_gpus=physical_gpus, popen=lambda *a, **k: FakeProcess(),
            gpu_query=gpu_query,
            checkpoint_required=None,
            **kwargs)

    def test_submit_date_id_command_and_duplicate(self):
        with mock.patch('a3_teacher.training_job._pid_identity', return_value='birth'):
            job = self.launch()
            self.assertRegex(job['job_id'], r'^\d{8}_\d{6}_001$')
            self.assertEqual(job['physical_gpus'], [2])
            self.assertTrue((self.root / 'logs' / f"{job['job_id']}.log").exists())
            self.assertEqual(self.launch()['job_id'], job['job_id'])

    def test_role_guard_holds_ledger_lock_and_rejects_before_training_events(self):
        from a3_teacher.ledger import Ledger, LedgerBusy, read_ledger
        called = []

        def guard():
            with self.assertRaises(LedgerBusy):
                Ledger(self.root)
            called.append(True)
            raise ValueError('stale role identity')

        with self.assertRaisesRegex(JobError, 'stale role identity'):
            self.launch(role_guard=guard)
        self.assertEqual(called, [True])
        rows, _ = read_ledger(self.root)
        self.assertFalse(any(row['event'] == 'course_training_submitted' for row in rows))

    def test_status_active_and_recover_live(self):
        with mock.patch('a3_teacher.training_job._pid_identity', return_value='birth'):
            job = self.launch()
        with mock.patch('a3_teacher.training_job._pid_identity', return_value='birth'):
            self.assertEqual(status(self.root, job['job_id'])['status'], 'running')
            self.assertEqual(recover(self.root)['jobs'][0]['status'], 'running')

    def test_status_and_read_jobs_are_read_only(self):
        with mock.patch('a3_teacher.training_job._pid_identity', return_value='birth'):
            job = self.launch()
        path = self.root / 'jobs' / f"{job['job_id']}.json"
        before = path.stat().st_mtime_ns
        status(self.root, job['job_id'])
        read_node_jobs(self.root, 'n1')
        self.assertEqual(before, path.stat().st_mtime_ns)

    def test_dead_process_unknown_never_resubmits_even_with_checkpoint(self):
        with mock.patch('a3_teacher.training_job._pid_identity', return_value='birth'):
            job = self.launch()
        checkpoint_dir = Path(job['checkpoint_dir'])
        checkpoint_dir.mkdir(parents=True)
        checkpoint = checkpoint_dir / 'checkpoints' / '100' / 'pretrained_model'
        checkpoint.mkdir(parents=True)
        (checkpoint / 'config.json').write_text('{}')
        (checkpoint / 'model.safetensors').write_bytes(b'fixture')
        (checkpoint_dir / 'training_receipt.json').write_text(json.dumps({
            'status': 'complete', 'stats_verified': True, 'strict_checkpoint_load': True,
            'checkpoint': str(checkpoint)}))
        job['checkpoint_required'] = None
        (self.root / 'jobs' / f"{job['job_id']}.json").write_text(json.dumps(job))
        with mock.patch('a3_teacher.training_job._pid_identity', return_value=None):
            result = recover(self.root)
        self.assertEqual(result['jobs'][0]['status'], 'stopped_unknown')
        self.assertTrue(result['jobs'][0]['checkpoint_complete'])
        self.assertFalse(result['resubmitted'])

    def test_incomplete_checkpoint_and_explicit_stop(self):
        with mock.patch('a3_teacher.training_job._pid_identity', return_value='birth'):
            job = self.launch()
        with mock.patch('a3_teacher.training_job._pid_identity', return_value='birth'), \
             mock.patch('a3_teacher.training_job.time.sleep'), \
             mock.patch('a3_teacher.training_job.time.monotonic', side_effect=[0, 6]), \
             mock.patch('a3_teacher.training_job._pid_identity', side_effect=['birth', None, None, None]):
            stopped = stop(self.root, job['job_id'], terminate=lambda pid: None)
        self.assertEqual(stopped['status'], 'stopped')
        self.assertFalse(stopped['checkpoint_complete'])

    def test_argv_shell_injection_rejected(self):
        with self.assertRaises(JobError):
            self.launch(command=['; rm -rf /'])

    def test_clock_union_pause_and_gpu_accumulation(self):
        self.assertEqual(_interval_union([[0, 10], [5, 20], [30, 35]]), 25)
        jobs = self.root / 'jobs'
        jobs.mkdir()
        (jobs / 'a.json').write_text(json.dumps({'node_id': 'n1', 'wall_intervals': [[0, 3600]],
            'gpu_hours': 2.0, 'running_since': None, 'gpu_count': 4}))
        self.assertEqual(_budget(self.root, 'n1', now=100)[0], 1.0)
        self.assertEqual(_budget(self.root, 'n1', now=100)[1], 2.0)

    def test_wall_limit_blocks_submission_before_querying_gpu(self):
        from a3_teacher.loop import build_status
        with Ledger(self.root) as ledger:
            ledger.add('exam_started', exam_id='budget', node_id='n1', model='m', task='2x5',
                       profile='basic', seeds=[1], max_steps=50)
            ledger.add('seed_completed', exam_id='budget', seed=1, valid=True, success=False,
                       steps=50, attempt=1, started_at=0, finished_at=28800, gpu='2')
        gpu_query = mock.Mock(side_effect=AssertionError('预算耗尽后无需查看 GPU'))
        with self.assertRaisesRegex(JobError, '节点墙钟已达上限'):
            self.launch(clock=lambda: 28800, gpu_query=gpu_query)
        gpu_query.assert_not_called()
        budget = build_status(self.root)['nodes'][0]['budget_used']
        self.assertEqual(budget['wall_hours_limit'], 8)
        self.assertEqual(budget['wall_hours_left'], 0)
        self.assertTrue(budget['time_limit_reached'])
        self.assertFalse((self.root / 'jobs').exists())

    def test_wall_limit_reports_existing_job_without_stopping_it(self):
        with mock.patch('a3_teacher.training_job._pid_identity', return_value='birth'):
            job = self.launch(clock=lambda: 0)
            with mock.patch('a3_teacher.training_job._stop_session') as stop_process:
                existing = self.launch(clock=lambda: 28800)
                stop_process.assert_not_called()
            result = status(self.root, job['job_id'], clock=lambda: 28800)
        self.assertEqual(existing['job_id'], job['job_id'])
        self.assertEqual(result['status'], 'running')
        self.assertTrue(result['time_limit_reached'])
        self.assertEqual(result['wall_hours_left'], 0)

    def test_exam_iso_interval_union_and_gpu_hours(self):
        from a3_teacher.ledger import Ledger
        with Ledger(self.root) as ledger:
            ledger.add('exam_started', exam_id='e1', node_id='n1', model='m', task='2x5',
                       profile='basic', seeds=[1], max_steps=50)
            ledger.add('seed_completed', exam_id='e1', seed=1, valid=True, success=True,
                       steps=2, attempt=1, started_at='2026-12-11T00:00:00+00:00',
                       finished_at='2026-12-11T00:20:00+00:00', gpu='0,2')
        wall, gpu = _budget(self.root, 'n1', now=0)
        self.assertEqual(wall, 1 / 3)
        self.assertAlmostEqual(gpu, 2 / 3)

    def test_unknown_job_retains_running_since_budget(self):
        with mock.patch('a3_teacher.training_job._pid_identity', return_value='birth'):
            job = self.launch(clock=lambda: 3600)
        job['status'] = 'stopped_unknown'
        job['running_since'] = 0
        job['last_seen_at'] = 7200
        job['unknown_at'] = '1970-01-01T02:00:00+00:00'
        (self.root / 'jobs' / f"{job['job_id']}.json").write_text(json.dumps(job))
        self.assertEqual(_budget(self.root, 'n1', now=7200)[0], 2)

    def test_completed_job_prevents_restart_from_initial_checkpoint(self):
        with mock.patch('a3_teacher.training_job._pid_identity', return_value='birth'):
            job = self.launch()
        job['status'] = 'completed'
        (self.root / 'jobs' / f"{job['job_id']}.json").write_text(json.dumps(job))
        with self.assertRaises(JobError):
            self.launch()

    def test_job_record_path_and_initial_checkpoint_are_contract_derived(self):
        with mock.patch('a3_teacher.training_job._pid_identity', return_value='birth'):
            job = self.launch()
        args = job['argv']
        self.assertEqual(args[args.index('--job-record') + 1],
                         str(self.root / 'jobs' / f"{job['job_id']}.json"))
        self.assertEqual(args[args.index('--initial-checkpoint') + 1], str(self.model))
        self.assertNotIn(str(self.root / 'model-parent'), args)

    def test_shared_smoke_requires_least_occupied_with_headroom(self):
        from a3_teacher.training_job import _require_free_gpus
        cards = [{'index': 0, 'memory_used': 18000, 'memory_total': 73415, 'utilization': 12},
                 {'index': 1, 'memory_used': 42000, 'memory_total': 73415, 'utilization': 0}]
        with self.assertRaisesRegex(JobError, '忙碌'):
            _require_free_gpus([0], cards)
        _require_free_gpus([0], cards, smoke_share=True)
        with self.assertRaisesRegex(JobError, '占用最低'):
            _require_free_gpus([1], cards, smoke_share=True)
        cards[0]['memory_total'] = 38000
        with self.assertRaisesRegex(JobError, '20 GiB'):
            _require_free_gpus([0], cards, smoke_share=True)

    def test_shared_resource_policy_allows_least_occupied_card_with_headroom(self):
        query = lambda *a, **k: type('Result', (), {
            'stdout': '0, 48000, 73415, 50\n3, 1200, 73415, 0'})()
        policy_dir = self.root / 'config'
        policy_dir.mkdir(exist_ok=True)
        policy = {
            'experiment_dir': str(self.root.resolve()),
            'contract_id': json.loads(self.contract_path.read_text())['contract_id'],
            'mode': 'least_memory_with_headroom',
            'minimum_free_mib': 40960,
        }
        (policy_dir / 'shared_resource_policy.json').write_text(json.dumps(policy), encoding='utf-8')
        with self.assertRaisesRegex(JobError, '最少显存占用卡'):
            self.launch(physical_gpus=[0], gpu_query=query)
        with mock.patch('a3_teacher.training_job._pid_identity', return_value='birth'):
            job = self.launch(physical_gpus=[3], gpu_query=query)
        self.assertEqual(job['physical_gpus'], [3])
        self.assertEqual(job['shared_resource_policy']['minimum_free_mib'], 40960)

    def test_busy_gpu_rejected_from_inventory(self):
        with self.assertRaises(JobError):
            self.launch(gpu_query=lambda *a, **k: type('Result', (), {
                'stdout': '2, 9000, 24576, 80'})())

    def test_training_argv_is_contract_derived(self):
        with mock.patch('a3_teacher.training_job._pid_identity', return_value='birth'):
            job = self.launch()
        self.assertEqual(job['argv'][:3], [job['argv'][0], '-m', 'a3_teacher.course_train'])
        self.assertIn('--steps', job['argv'])
        self.assertIn('1000', job['argv'])
        self.assertIn(str(self.root / 'checkpoints' / 'n1' / job['job_id']), job['argv'])

    def test_submit_rejects_changed_source_snapshot_before_launch(self):
        self.data_info.write_text('{"changed":true}')
        gpu_query = mock.Mock(side_effect=AssertionError('快照改变后无需查询资源'))
        with self.assertRaisesRegex(JobError, '数据源元数据已变化'):
            self.launch(gpu_query=gpu_query)
        gpu_query.assert_not_called()
        self.assertFalse((self.root / 'jobs').exists())

    def test_manifest_or_contract_mismatch_rejected(self):
        with self.assertRaisesRegex(JobError, '必须恰有一个 node_created'):
            submit(self.root, contract_path=self.contract_path, node_id='wrong',
                cwd=self.cwd, physical_gpus=[0], popen=lambda *a, **k: FakeProcess())

    @unittest.skipUnless(sys.platform.startswith('linux'), '需要 Linux /proc')
    def test_pid_identity_requires_nonempty_and_parses_spaces(self):
        self.assertFalse(_alive({'pid': 1, 'pid_identity': None}))
        with mock.patch.object(Path, 'read_text', return_value=(
                '123 (worker ) with spaces) S 1 123 123 ' + '0 ' * 15 + '987 0')):
            self.assertEqual(_pid_identity(123), '987')

    def test_worker_waits_for_completion_lock(self):
        from contextlib import contextmanager
        from a3_teacher import job_worker, training_job
        with mock.patch('a3_teacher.training_job._pid_identity', return_value='birth'):
            job = self.launch()
        job_path = self.root / 'jobs' / f"{job['job_id']}.json"
        Path(job['checkpoint_dir']).mkdir(parents=True)
        lock_calls = []
        @contextmanager
        def lock(root, *, wait=False):
            lock_calls.append(wait)
            if len(lock_calls) > 1 and not wait:
                raise JobError('训练结束时另一进程持锁')
            with training_job._job_lock(root):
                yield
        with mock.patch.object(job_worker, '_job_lock', lock), \
             mock.patch.object(job_worker.os, 'getpid', return_value=job['pid']), \
             mock.patch.object(training_job, '_pid_identity', return_value='birth'), \
             mock.patch.object(job_worker.subprocess, 'Popen', return_value=mock.Mock(pid=123, **{'wait.return_value': 0})), \
             mock.patch.object(training_job, '_checkpoint_status', return_value=(True, [])):
            self.assertEqual(job_worker.main([str(job_path)]), 0)
        self.assertEqual(json.loads(job_path.read_text())['status'], 'completed')

    def test_unknown_budget_does_not_grow_when_dead(self):
        with mock.patch('a3_teacher.training_job._pid_identity', return_value='birth'):
            job = self.launch(clock=lambda: 0)
        with mock.patch('a3_teacher.training_job._pid_identity', return_value=None):
            before = status(self.root, job['job_id'], clock=lambda: 7200)
            recover(self.root, clock=lambda: 7200)
            after = status(self.root, job['job_id'], clock=lambda: 14400)
        self.assertEqual(before['wall_hours_used'], 0)
        self.assertEqual(after['wall_hours_used'], 0)
        self.assertTrue(after['budget_uncertain'])

    @unittest.skipUnless(sys.platform.startswith('linux'), '需要 Linux 进程会话')
    def test_worker_exit_does_not_stop_sigterm_ignoring_child(self):
        from a3_teacher.training_job import _save
        jobs = self.root / 'jobs'
        jobs.mkdir()
        ready = self.root / 'ready'
        program = ('import os,signal,time; from pathlib import Path; '
                   'signal.signal(signal.SIGTERM, signal.SIG_IGN); '
                   f'Path({str(ready)!r}).write_text(str(os.getpid())); time.sleep(60)')
        worker = subprocess.Popen([sys.executable, '-c',
            'import subprocess,sys; subprocess.Popen([sys.executable,"-c",sys.argv[1]]).wait()',
            program], start_new_session=True)
        self.addCleanup(lambda: worker.kill() if worker.poll() is None else None)
        deadline = time.monotonic() + 5
        while not ready.exists() and time.monotonic() < deadline:
            time.sleep(.02)
        child_pid = int(ready.read_text())
        child_identity = _pid_identity(child_pid)
        def cleanup_child():
            if _pid_identity(child_pid) == child_identity:
                os.kill(child_pid, 9)
            worker.wait(timeout=5)
        self.addCleanup(cleanup_child)
        record = {'job_id': 'tree', 'node_id': 'n1', 'status': 'running',
                  'pid': worker.pid, 'pid_identity': _pid_identity(worker.pid),
                  'training_pid': child_pid, 'training_pid_identity': child_identity,
                  'session_id': worker.pid, 'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
                  'running_since': time.time(), 'checkpoint_dir': str(self.root / 'absent')}
        _save(jobs / 'tree.json', record)
        worker.kill()
        worker.wait(timeout=5)
        self.assertEqual(stop(self.root, 'tree')['status'], 'stopped')
        self.assertIsNone(_pid_identity(child_pid))

    @unittest.skipUnless(sys.platform.startswith('linux'), '需要 Linux 作业锁')
    def test_real_worker_waits_for_parent_at_start_and_finish(self):
        from a3_teacher.ledger import read_ledger
        from a3_teacher.training_job import _job_lock, _training_argv
        release = self.cwd / 'release'
        locks = self.cwd / 'locks'
        train_program = '''
import json, sys, time
from pathlib import Path
output, release = map(Path, sys.argv[1:])
model = output / 'checkpoints' / '000001' / 'pretrained_model'
model.mkdir(parents=True)
(model / 'config.json').write_text('{}')
(model / 'model.safetensors').write_bytes(b'fixture')
(output / 'training_receipt.json').write_text(json.dumps(dict(
    status='complete', stats_verified=True, strict_checkpoint_load=True, checkpoint=str(model))))
for _ in range(500):
    if release.exists():
        break
    time.sleep(.02)
else:
    raise SystemExit(77)
'''
        worker_program = '''
import sys
from pathlib import Path
from a3_teacher import job_worker
original = job_worker._job_lock

def observed_lock(*args, **kwargs):
    with Path(sys.argv[1]).open('a') as stream:
        stream.write(str(kwargs.get('wait', False)) + '\\n')
    return original(*args, **kwargs)

job_worker._job_lock = observed_lock
raise SystemExit(job_worker.main([sys.argv[2]]))
'''
        def await_condition(condition):
            deadline = time.monotonic() + 8
            while not condition():
                self.assertLess(time.monotonic(), deadline)
                time.sleep(.02)

        def argv(contract, *, manifest, checkpoint, output, resume_step=0):
            return [sys.executable, '-c', train_program, str(output), str(release)]

        def start_worker(args, **options):
            options['cwd'] = Path(__file__).resolve().parents[1]
            worker = subprocess.Popen([sys.executable, '-c', worker_program, str(locks), args[-1]], **options)
            processes.append(worker)
            # 在 submit 仍持锁时，等 worker 走到第一次锁获取。
            await_condition(lambda: locks.exists() and locks.read_text().splitlines())
            self.assertEqual(locks.read_text().splitlines(), ['True'])
            self.assertFalse(any((self.root / 'checkpoints').glob('*/*/training_receipt.json')))
            return worker

        processes = []
        try:
            with mock.patch('a3_teacher.training_job._training_argv', side_effect=argv):
                job = submit(self.root, contract_path=self.contract_path, node_id='n1', cwd=self.cwd,
                             physical_gpus=[2], popen=start_worker,
                             gpu_query=lambda *a, **k: mock.Mock(stdout='2, 0, 24576, 0'))
            receipt = Path(job['checkpoint_dir']) / 'training_receipt.json'
            await_condition(receipt.is_file)
            with _job_lock(self.root):
                release.touch()
                await_condition(lambda: len(locks.read_text().splitlines()) == 2)
                self.assertEqual(locks.read_text().splitlines(), ['True', 'True'])
                self.assertIsNone(processes[0].poll())
            self.assertEqual(processes[0].wait(timeout=8), 0)
            self.assertEqual(status(self.root, job['job_id'])['status'], 'completed')
            rows, _ = read_ledger(self.root)
            self.assertEqual(sum(row['event'] == 'course_training_completed' for row in rows), 1)
        finally:
            release.touch()
            for worker in processes:
                try:
                    worker.wait(timeout=12)
                except subprocess.TimeoutExpired:
                    worker.kill()
                    worker.wait(timeout=5)

    @unittest.skipIf(os.name == 'nt', '真实账本 worker smoke 需要 WSL/Linux fcntl')
    def test_real_cpu_worker_lifecycle_and_process_group_stop(self):
        from a3_teacher.training_job import _save, _job_lock, _pid_identity
        jobs = self.root / 'jobs'
        jobs.mkdir(exist_ok=True)
        job_id = '20261211_000001_001'
        output = self.root / 'checkpoints' / 'n1' / job_id
        record = {'schema_version': 1, 'job_id': job_id, 'node_id': 'n1',
            'contract_id': self.contract_id, 'status': 'submitted',
            'argv': [sys.executable, '-c', 'import time; time.sleep(30)'],
            'cwd': str(self.cwd), 'physical_gpus': [0], 'gpu_count': 1,
            'checkpoint_dir': str(output), 'checkpoint_required': ['no-such-file'],
            'checkpoint_complete': False, 'wall_intervals': [], 'gpu_hours': 0,
            'running_since': None, 'pid': None, 'pid_identity': None}
        path = jobs / f'{job_id}.json'
        _save(path, record)
        with _job_lock(self.root):
            worker = subprocess.Popen([sys.executable, '-m', 'a3_teacher.job_worker', str(path)],
                              cwd=str(Path(__file__).resolve().parents[1]),
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                              start_new_session=True)
            record.update(status='running', pid=worker.pid, pid_identity=_pid_identity(worker.pid),
                          running_since=time.time())
            _save(path, record)
            with Ledger(self.root) as ledger:
                ledger.add('course_training_submitted', job_id=job_id, node_id='n1',
                           contract_id=self.contract_id, command=record['argv'], pid=worker.pid,
                           physical_gpus=[0], started_at='2026-12-11T00:00:00+00:00',
                           checkpoint_dir=str(output))
                ledger.add('node_started', node_id='n1', attempt=1, command=record['argv'],
                           gpu='0', render='none', started_at='2026-12-11T00:00:00+00:00',
                           pid=worker.pid, job_id=job_id)
        with worker:
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                current = json.loads(path.read_text(encoding='utf-8'))
                if current.get('training_pid'):
                    break
                time.sleep(.02)
            current = json.loads(path.read_text(encoding='utf-8'))
            self.assertEqual(current['status'], 'running')
            child_pid = current['training_pid']
            self.assertEqual(stop(self.root, job_id)['status'], 'stopped')
            worker.wait(timeout=5)
            self.assertIsNone(_pid_identity(child_pid))
        current = json.loads(path.read_text(encoding='utf-8'))
        self.assertEqual(current['status'], 'stopped')


if __name__ == '__main__':
    unittest.main()
