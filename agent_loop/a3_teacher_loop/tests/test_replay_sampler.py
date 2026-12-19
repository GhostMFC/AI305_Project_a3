import unittest

from a3_teacher.course_data import FrameRecord, partition_indices, build_frame_index
from a3_teacher.replay_sampler import ReplayBatchSampler, half_up, ratio_for_stage
from a3_teacher.course_train import _CumulativeDataset


class ReplaySamplerTest(unittest.TestCase):
    def test_half_up_and_cumulative_ratio(self):
        self.assertEqual(half_up(16.0), 16)
        self.assertEqual(half_up(16.5), 17)
        sampler = ReplayBatchSampler(range(100), range(100, 200), batch_size=32,
                                     old_ratio=.65, seed=3)
        batches = list(sampler)
        self.assertEqual(len(batches), 6)
        self.assertEqual(sampler.summary()['old_samples'], 125)
        self.assertLessEqual(abs(125 / 192 - .65), 1 / 32)

    def test_empty_partition_and_short_tail(self):
        sampler = ReplayBatchSampler([], range(5), batch_size=4,
                                     old_ratio=.5, drop_last=False)
        self.assertEqual(list(sampler), [[0, 1, 2, 3], [4]])
        self.assertEqual(sampler.quotas[0].fallback, 'old_empty')

    def test_partition_keeps_stage_labels(self):
        records = [FrameRecord(0, 'S1-A', 0), FrameRecord(1, 'S2', 0),
                   FrameRecord(2, 'S2', 0)]
        self.assertEqual(partition_indices(records, 'S2'), ((0,), (1, 2)))
        with self.assertRaises(ValueError):
            partition_indices(records, 'S1-A')

    def test_episode_tail_filter_preserves_source_offsets(self):
        manifest = {'schema_version': 1, 'manifest_id': 'test', 'episodes': [
            {'stage': 'S1-A', 'source': 'old', 'path': '.', 'episode_count': 2, 'frame_count': 7},
            {'stage': 'S2', 'source': 'new', 'path': '.', 'episode_count': 1, 'frame_count': 5}]}
        records = build_frame_index(manifest, {'old': {'episodes': {'length': [3, 4]}},
                                              'new': {'episodes': {'length': [5]}}},
                                    drop_n_last_frames=2)
        self.assertEqual(partition_indices(records, 'S2'), ((0, 3, 4), (7, 8, 9)))
        self.assertEqual([record.episode for record in records], [0, 1, 1, 2, 2, 2])

    def test_all_course_ratios(self):
        for ratio in (.5, .65, .8, .9):
            sampler = ReplayBatchSampler(range(200), range(200, 400),
                                         batch_size=32, old_ratio=ratio, seed=12)
            batches = list(sampler)
            duplicate = ReplayBatchSampler(range(200), range(200, 400),
                                           batch_size=32, old_ratio=ratio, seed=12)
            self.assertEqual(batches, list(duplicate))
            used = 0
            for number, batch in enumerate(batches, 1):
                used += sum(index < 200 for index in batch)
                self.assertLessEqual(abs(used - number * 32 * ratio), .5000001)
                self.assertEqual(len(set(batch)), len(batch))
        for stage in ('S1-B', 'S2', 'S3'):
            self.assertEqual(ratio_for_stage(stage), .50)
            self.assertEqual(ratio_for_stage(stage, rollback=True), .65)
        self.assertEqual(ratio_for_stage('S4'), .80)
        self.assertEqual(ratio_for_stage('S4', rollback=True), .90)

    def test_reject_duplicate_indices_and_too_small_pool(self):
        with self.assertRaises(ValueError):
            ReplayBatchSampler([1, 1], [2], batch_size=2, old_ratio=.5)
        with self.assertRaises(ValueError):
            list(ReplayBatchSampler([0], range(1, 10), batch_size=4, old_ratio=.8))

    def test_seed_shuffles_blocks_without_reordering_time(self):
        indices = [0, 1, 10, 11, 20, 21, 30, 31]
        sampler = ReplayBatchSampler([], indices, batch_size=2, old_ratio=0, seed=3)
        first = list(sampler)
        sampler.set_epoch(0)
        self.assertEqual(first, list(sampler))
        self.assertTrue(all(batch[1] == batch[0] + 1 for batch in first))

    def test_no_duplicate_or_out_of_range_indices(self):
        sampler = ReplayBatchSampler(range(7), range(7, 13), batch_size=4,
                                     old_ratio=.5, seed=0, drop_last=False)
        values = [index for batch in sampler for index in batch]
        self.assertEqual(len(values), len(set(values)))
        self.assertEqual(set(values), set(range(13)))

    def test_cumulative_dataset_is_read_only_index_view(self):
        class Meta:
            fps = 20
            features = {'action': {'dtype': 'float32', 'shape': [1]}}
            episodes = {'dataset_from_index': [0], 'dataset_to_index': [2]}
            stats = {'action': {'mean': [0], 'std': [1]},
                     'observation.state': {'mean': [0], 'std': [1]}}
        class Dataset:
            repo_id = 'local/x'
            root = '.'
            meta = Meta()
            def __len__(self): return 2
            def __getitem__(self, index): return {'index': index}
        view = _CumulativeDataset([Dataset(), Dataset()], ['S1-B', 'S2'],
                                  {'action': {'mean': [5], 'std': [2]},
                                   'observation.state': {'mean': [6], 'std': [3]}})
        self.assertEqual(view.num_frames, 4)
        self.assertEqual(view[2], {'index': 0})
        self.assertEqual(view.meta.stats['action']['mean'], [5])

    def test_cumulative_dataset_drops_unused_extra_features_and_checks_required(self):
        stats = {'action': {'mean': [0.0] * 8, 'std': [1.0] * 8},
                 'observation.state': {'mean': [0.0] * 8, 'std': [1.0] * 8}}

        class FullMeta:
            fps = 20
            def __init__(self):
                self.info = {'features': {
                    'action': {'dtype': 'float32', 'shape': [8], 'names': [f'action_{i}' for i in range(8)]},
                    'observation.state': {'dtype': 'float32', 'shape': [8], 'names': [f'state_{i}' for i in range(8)]},
                    'observation.velocity': {'dtype': 'float32', 'shape': [16], 'names': None},
                }}
            @property
            def features(self):
                return self.info['features']
            episodes = {'dataset_from_index': [0], 'dataset_to_index': [2]}

        class SlimMeta:
            fps = 20
            features = {
                'action': {'dtype': 'float32', 'shape': [8], 'names': [f'left_{i}' for i in range(8)]},
                'observation.state': {'dtype': 'float32', 'shape': [8], 'names': [f'left_{i}' for i in range(8)]},
            }
            episodes = {'dataset_from_index': [0], 'dataset_to_index': [2]}

        class FakeDs:
            repo_id = 'local'
            root = '.'
            def __init__(self, meta_cls, with_vel):
                self.meta = meta_cls()
                self.meta.stats = {k: {'mean': [0.0] * 8, 'std': [1.0] * 8} for k in stats}
                self._with_vel = with_vel
            def __len__(self):
                return 2
            def __getitem__(self, idx):
                row = {'action': [idx] * 8, 'observation.state': [idx] * 8}
                if self._with_vel:
                    row['observation.velocity'] = [0.0] * 16
                return row

        ds_full = FakeDs(FullMeta, True)
        ds_slim = FakeDs(SlimMeta, False)
        view = _CumulativeDataset([ds_full, ds_slim], ['S1-A', 'S1-B'], stats,
                                  required_features={'action', 'observation.state'})
        self.assertEqual(view.disabled_features, frozenset({'observation.velocity'}))
        self.assertEqual(set(view[0].keys()), set(view[2].keys()))
        self.assertNotIn('observation.velocity', view.meta.features)
        with self.assertRaisesRegex(ValueError, '缺少策略所需训练张量'):
            _CumulativeDataset([ds_full, ds_slim], ['S1-A', 'S1-B'], stats,
                               required_features={'action', 'observation.velocity'})
