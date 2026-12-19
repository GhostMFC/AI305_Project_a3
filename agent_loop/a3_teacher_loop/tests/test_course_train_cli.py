"""合同命令必须被真实解析器完整接受，不导入训练依赖。"""
import contextlib
import io
import json
import os
import sys
from types import ModuleType, SimpleNamespace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from a3_teacher.course_train import main, run_training, _FlatteningSampler
from a3_teacher.training_job import _training_argv
from a3_teacher.replay_sampler import ReplayBatchSampler


class CourseTrainCliTest(unittest.TestCase):
    def test_contract_command_preserves_training_values(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            contract = {'stage': 'S1-A', 'training': {
                'steps': 100, 'batch_size': 32, 'seed': 17,
                'lr': 5e-5, 'warmup_steps': 50, 'decay_steps': 1000,
                'decay_lr': 5e-6, 'replay_ratio': 0, 'workers': 0}}
            argv = _training_argv(contract, manifest=root / 'manifest.json',
                                  checkpoint=root / 'parent',
                                  output=root / 'checkpoints' / 'node' / 'job')
            with patch('a3_teacher.course_train.run_training', return_value={}) as train:
                with contextlib.redirect_stdout(io.StringIO()):
                    main(argv[3:])
            values = train.call_args.kwargs
            self.assertEqual(values['model'], root / 'parent')
            self.assertEqual(values['lr'], 5e-5)
            self.assertEqual(values['decay_steps'], 1000)
            self.assertEqual(values['old_ratio'], 0)
            self.assertEqual(values['job_record'], root / 'jobs' / 'job.json')

    def test_sampler_length_has_no_iteration_side_effect(self):
        replay = ReplayBatchSampler(range(10), range(10, 20), batch_size=4, old_ratio=.5)
        flat = _FlatteningSampler(replay)
        self.assertEqual(len(flat), 20)
        self.assertEqual(replay.epoch, 0)

    def test_resume_skips_consumed_batches_across_epoch_and_short_tail(self):
        def replay():
            return ReplayBatchSampler(range(10), range(10, 19), batch_size=4, old_ratio=.65,
                                      seed=17, drop_last=False, episode_boundaries=[0, 5, 10, 15])
        uninterrupted = _FlatteningSampler(replay())
        first = list(uninterrupted)
        second = list(uninterrupted)
        third = list(uninterrupted)
        seen = []
        resumed = _FlatteningSampler(replay(), on_batch=lambda epoch, quota: seen.append((epoch, quota.batch)),
                                     resume_step=7)
        self.assertEqual(len(resumed), len(second) - 8)
        self.assertEqual(list(resumed), second[8:])
        self.assertEqual(len(resumed), len(first))
        self.assertEqual(list(resumed), third)
        self.assertEqual(seen[0], (1, 2))

    def test_tail_is_derived_from_action_offsets(self):
        from a3_teacher.course_train import _action_tail_frames

        self.assertEqual(_action_tail_frames(SimpleNamespace(action_delta_indices=range(50))), 49)
        self.assertEqual(_action_tail_frames(SimpleNamespace(action_delta_indices=[0])), 0)
        self.assertEqual(_action_tail_frames(SimpleNamespace(
            action_delta_indices=[0, 2, 4], drop_n_last_frames=6)), 6)

    def test_replay_log_records_consumed_batches_across_epochs(self):
        from a3_teacher.course_train import _ReplayLog

        with tempfile.TemporaryDirectory() as temp:
            audit = _ReplayLog(Path(temp) / 'quota.jsonl', batch_size=4, old_ratio=.5)
            sampler = ReplayBatchSampler([], range(5), batch_size=4, old_ratio=.5,
                                         drop_last=False)
            flat = _FlatteningSampler(sampler, on_batch=audit.enqueue)
            list(flat)
            list(flat)
            audit.consume({'action': [0] * 4})
            audit.consume({'action': [0]})
            audit.consume({'action': [0] * 4})
            rows = [json.loads(line) for line in audit.path.read_text().splitlines()]
            self.assertEqual([(r['epoch'], r['batch'], r['new_samples']) for r in rows],
                             [(0, 0, 4), (0, 1, 5), (1, 0, 9)])
            self.assertEqual([r['short_batch'] for r in rows], [False, True, False])
            self.assertEqual([r['fallback'] for r in rows], ['old_empty'] * 3)
            self.assertEqual(audit.summary()['actual_old_ratio'], 0)
            self.assertEqual(audit.summary()['batches'], 3)

    def test_training_entry_filters_tail_and_logs_only_batches_taken_by_trainer(self):
        trainer = ModuleType('lerobot.scripts.lerobot_train')
        parent = ModuleType('lerobot')
        scripts = ModuleType('lerobot.scripts')
        parent.scripts, scripts.lerobot_train = scripts, trainer
        modules = {module.__name__: module for module in (parent, scripts, trainer)}
        for name, attrs in {
            'dataset_metadata': {'LeRobotDatasetMetadata': lambda *a, **kw: None},
            'factory': {'resolve_delta_timestamps': lambda policy, meta: policy.action_delta_indices},
            'transforms': {'ImageTransforms': None},
        }.items():
            module = ModuleType('lerobot.datasets.' + name)
            vars(module).update(attrs)
            modules[module.__name__] = module

        class FakeDataset:
            def __init__(self, source, *, root, delta_timestamps, **kwargs):
                self.repo_id, self.root, self.offsets = source, root, delta_timestamps
                self.meta = SimpleNamespace(stats={}, episodes={
                    'dataset_from_index': [0, 5, 7], 'dataset_to_index': [5, 7, 9]})

            def __len__(self):
                return 9

            def __getitem__(self, index):
                end = next(end for end in self.meta.episodes['dataset_to_index'] if index < end)
                assert index + max(self.offsets) < end, 'the trainer took a padded action chunk'
                return index

        class FakeEpisodeAwareSampler:
            def __init__(self, starts, ends, *, episode_indices_to_use, drop_n_first_frames,
                         drop_n_last_frames, shuffle):
                self.indices = [i for start, end in zip(starts, ends)
                                for i in range(start + drop_n_first_frames, end - drop_n_last_frames)]

        dataset_module = ModuleType('lerobot.datasets.lerobot_dataset')
        dataset_module.LeRobotDataset = FakeDataset
        modules[dataset_module.__name__] = dataset_module
        trainer.make_dataset, trainer.EpisodeAwareSampler = None, FakeEpisodeAwareSampler
        trainer.cycle = iter
        consumed = []

        def train():
            cfg = SimpleNamespace(
                policy=SimpleNamespace(action_delta_indices=[0, 1, 2]), tolerance_s=1e-4,
                dataset=SimpleNamespace(image_transforms=SimpleNamespace(enable=False),
                                        revision=None, video_backend='fake'))
            dataset = trainer.make_dataset(cfg)
            indices = list(trainer.EpisodeAwareSampler(
                dataset.meta.episodes['dataset_from_index'], dataset.meta.episodes['dataset_to_index'],
                episode_indices_to_use=dataset.episodes, drop_n_last_frames=cfg.policy.drop_n_last_frames,
                shuffle=True))
            self.assertEqual(indices, [0, 1, 2])
            batches = [{'action': [dataset[i] for i in indices[start:start + 2]]}
                       for start in range(0, len(indices), 2)]
            consumed.append(next(trainer.cycle(batches)))

        trainer.train = train
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest = root / 'manifest.json'
            manifest.write_text(json.dumps({'schema_version': 1, 'manifest_id': 'synthetic',
                'selected_episode_indices': [0], 'selection_budget': {'effective_starts': 3},
                'episodes': [{'stage': 'S1-A', 'source': '845', 'path': str(root),
                              'episode_count': 3, 'frame_count': 9}]}))
            with (patch.dict(sys.modules, modules), patch.dict(os.environ),
                  patch('a3_teacher.course_train._check_job_record', return_value={'contract_path': 'unused'}),
                  patch('a3_teacher.contract.load_contract', return_value={'training': {}}),
                  patch('a3_teacher.course_train.validate_course_sources'),
                  patch('a3_teacher.course_train._validate_manifest'),
                  patch('a3_teacher.course_train.parent_stats_from_checkpoint', return_value={}),
                  patch('a3_teacher.course_train.build_training_view'),
                  patch('a3_teacher.course_train.verify_view', return_value={'bitwise': True}),
                  patch('a3_teacher.course_train._strict_checkpoint_load', return_value=False)):
                receipt = run_training(manifest, current_stage='S1-A', parent_checkpoint=root,
                                       model=root, output_dir=root / 'job', steps=1, batch_size=2)
            log_rows = Path(receipt['replay']['quota_log']).read_text().splitlines()
            self.assertEqual(len(log_rows), 1)
            self.assertEqual(json.loads(log_rows[0])['new_samples'], 2)
            selection = json.loads((root / 'job' / 'selection_runtime.json').read_text())
            self.assertEqual(selection['selected_episode_indices'], [0])
            self.assertEqual(selection['effective_starts'], 3)
        self.assertEqual(consumed, [{'action': [0, 1]}])
        self.assertIs(trainer.cycle, iter)
        self.assertIs(trainer.EpisodeAwareSampler, FakeEpisodeAwareSampler)

    def test_extra_overrides_are_rejected(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main(['--optimizer.lr=1'])
