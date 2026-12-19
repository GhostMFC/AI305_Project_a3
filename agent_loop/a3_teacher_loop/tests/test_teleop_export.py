"""仅验证导出入口的拒绝边界，不伪造正式 LeRobot 产物。"""

from pathlib import Path
import json
import tempfile
import unittest
from unittest import mock

from a3_teacher.teleop_export import export_pair, validate_saved_export


class TeleopExportTest(unittest.TestCase):
    def _fixture(self, directory):
        import cv2
        import numpy as np
        import pyarrow as pa
        import pyarrow.parquet as pq
        from PIL import Image

        root = Path(directory) / 'dataset'
        (root / 'meta' / 'episodes').mkdir(parents=True)
        (root / 'data').mkdir()
        rows, episodes, tracks, bindings = [], [], [], []
        for episode, track_name in enumerate(('A', 'B')):
            records = []
            meta = {'episode_index': episode, 'length': 2}
            for frame in range(2):
                png_dir = Path(directory) / track_name / str(frame)
                png_dir.mkdir(parents=True)
                for camera in ('front', 'left_wrist', 'right_wrist'):
                    Image.new('RGB', (16, 16), (40 + episode * 80 + frame * 20,) * 3).save(png_dir / f'{camera}.png')
                state = [float(episode + frame)] * 8
                action = [float(episode - frame)] * 8
                records.append({'left8_state': state, 'left8_action': action, 'frame_dir': str(png_dir)})
                rows.append({'index': len(rows), 'episode_index': episode, 'frame_index': frame,
                             'timestamp': frame / 20, 'task_index': 0,
                             'observation.state': state, 'action': action})
            for camera in ('front', 'left_wrist', 'right_wrist'):
                key = f'observation.images.{camera}'
                video = root / 'videos' / key / f'chunk-000/file-{episode:03d}.mp4'
                video.parent.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'mp4v'), 20, (16, 16))
                if not writer.isOpened():
                    self.skipTest('CPU mp4v encoder unavailable')
                for frame in range(2):
                    writer.write(np.full((16, 16, 3), 40 + episode * 80 + frame * 20, np.uint8))
                writer.release()
                meta.update({f'videos/{key}/chunk_index': 0,
                             f'videos/{key}/file_index': episode,
                             f'videos/{key}/from_timestamp': 0.0,
                             f'videos/{key}/to_timestamp': 0.1})
            episodes.append(meta)
            track = {'pair_id': 'synthetic', 'track': track_name, 'records': records, 'case': {},
                     'task': 'prefilled', 'profile': 'basic', 'seed': 24001, 'start_step': episode * 150}
            tracks.append(track)
            bindings.append({'episode_index': episode, 'track': track_name, 'frames': 2, 'case': {},
                             'task': 'prefilled', 'profile': 'basic', 'seed': 24001,
                             'branch_step': episode * 150})
        paths = [Path(directory) / f'{name}.json' for name in ('A', 'B')]
        for path, track in zip(paths, tracks):
            path.write_text(json.dumps(track), encoding='utf-8')
        features = {'observation.state': {'shape': [8]}, 'action': {'shape': [8]}}
        features.update({f'observation.images.{camera}': {'dtype': 'video'}
                         for camera in ('front', 'left_wrist', 'right_wrist')})
        info = {'codebase_version': 'v3.0', 'fps': 20, 'total_episodes': 2,
                'total_frames': 4, 'features': features,
                'video_path': 'videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4'}
        (root / 'meta/info.json').write_text(json.dumps(info), encoding='utf-8')
        (root / 'meta/stats.json').write_text('{}', encoding='utf-8')
        pq.write_table(pa.Table.from_pylist(rows), root / 'data/part.parquet')
        pq.write_table(pa.Table.from_pylist(episodes), root / 'meta/episodes/part.parquet')
        pq.write_table(pa.Table.from_pylist([{'task_index': 0, 'task': 'Fill the target box.'}]), root / 'meta/tasks.parquet')
        (root / 'teleop_export.json').write_text(json.dumps({
            'trajectories': [str(path.resolve()) for path in paths], 'pair_id': 'synthetic',
            'instruction': 'Fill the target box.', 'fps': 20, 'episodes': bindings}), encoding='utf-8')
        return root, paths, tracks

    def test_cpu_parquet_video_chain_and_action_tampering(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory() as directory:
            root, paths, tracks = self._fixture(directory)
            with mock.patch('a3_teacher.teleop_export._sources', return_value=tracks):
                result = validate_saved_export(*paths, root)
                self.assertTrue(result['ok'], result)
                self.assertEqual(result['video_frames_checked'], 12)
                rows = pq.read_table(root / 'data/part.parquet').to_pylist()
                rows[0]['action'][0] += 1
                pq.write_table(pa.Table.from_pylist(rows), root / 'data/part.parquet')
                self.assertFalse(validate_saved_export(*paths, root)['ok'])

    def test_cpu_video_swap_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root, paths, tracks = self._fixture(directory)
            front = root / 'videos/observation.images.front/chunk-000'
            (front / 'file-000.mp4').write_bytes((front / 'file-001.mp4').read_bytes())
            with mock.patch('a3_teacher.teleop_export._sources', return_value=tracks):
                self.assertFalse(validate_saved_export(*paths, root)['ok'])

    def test_export_reuses_writer_and_passes_left8_frames(self):
        with tempfile.TemporaryDirectory() as directory:
            _, paths, tracks = self._fixture(directory)
            destination = Path(directory) / 'written'
            writer = mock.Mock()

            def create(**kwargs):
                kwargs['root'].mkdir()
                self.assertEqual(kwargs['features']['action']['shape'], (8,))
                self.assertTrue(kwargs['use_videos'])
                return writer

            dataset_type = mock.Mock()
            dataset_type.create.side_effect = create
            with mock.patch('a3_teacher.teleop_export._dependencies', return_value=dataset_type), \
                    mock.patch('a3_teacher.teleop_export._sources', return_value=tracks), \
                    mock.patch('a3_teacher.teleop_export.validate_saved_export', return_value={'ok': True}):
                result = export_pair(*paths, destination)
            self.assertTrue(result['ok'])
            self.assertEqual(writer.add_frame.call_count, 4)
            self.assertEqual(writer.save_episode.call_count, 2)
            writer.finalize.assert_called_once()
            payload = writer.add_frame.call_args_list[0].args[0]
            self.assertEqual(payload['action'].shape, (8,))
            self.assertEqual(payload['observation.state'].shape, (8,))
            self.assertEqual(payload['task'], 'Fill the target box.')
            self.assertTrue((destination / 'teleop_export.json').is_file())

    def test_missing_lerobot_dependency_rejects_before_writing(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / 'dataset'
            with mock.patch('a3_teacher.teleop_export._dependencies',
                            side_effect=RuntimeError('缺少 LeRobot v3/pyarrow/视频导出依赖')):
                with self.assertRaisesRegex(RuntimeError, 'LeRobot'):
                    export_pair('a.json', 'b.json', destination)
            self.assertFalse(destination.exists())

    def test_validation_missing_dataset_is_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            result = validate_saved_export('a.json', 'b.json', Path(directory) / 'missing')
            self.assertFalse(result['ok'])
            self.assertTrue(result['reasons'])

    def test_export_does_not_accept_passed_flag(self):
        with tempfile.TemporaryDirectory() as directory:
            with mock.patch('a3_teacher.teleop_export._dependencies', return_value=object()), \
                    mock.patch('a3_teacher.teleop_export._sources', side_effect=ValueError('双轨程序重审未通过')):
                with self.assertRaisesRegex(ValueError, '程序重审'):
                    export_pair('a.json', 'b.json', Path(directory) / 'dataset')


if __name__ == '__main__':
    unittest.main()
