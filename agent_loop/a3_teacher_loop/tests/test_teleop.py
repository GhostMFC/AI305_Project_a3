"""teleop 双轨磁盘审计；不启动真实仿真。"""

import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from a3_teacher.teleop import TeleopService, _Track, audit_saved_pair


def _archive_row(step):
    return {
        'step': step,
        'observation_before': {'observation.state': [0.1] * 16},
        'applied_action': [0.0] * 7 + [1.0] + [0.2] * 7 + [1.0],
        'after': {'success': False},
    }


class FakeArchive:
    def __init__(self, _path):
        pass

    def row(self, step):
        return _archive_row(step)


class TeleopAuditTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        patcher = mock.patch('a3_teacher.teleop._verify_physics')
        patcher.start()
        self.addCleanup(patcher.stop)
        self.case = {'archive_id': 'formal/seed_24001', 'checkpoint': 'ckpt',
                     'task': 'prefilled/basic', 'seed': 24001, 'repeat': 1, 'attempt': 1}

    def tearDown(self):
        self.temp.cleanup()

    def _trajectory(self, name, start, failure=200):
        folder = self.root / name
        folder.mkdir()
        frame = folder / 'frame'
        frame.mkdir()
        for camera in ('front', 'left_wrist', 'right_wrist'):
            from PIL import Image
            Image.new('RGB', (4, 4), (20, 30, 40)).save(frame / f'{camera}.png')
        applied = [0.0] * 7 + [1.0] + [0.2] * 7 + [1.0]
        if name == 'B':
            applied[0] = 0.01
        judge = {'safety_reason': None, 'outside_count': 0, 'target_counts': [10],
                 'target_quotas': [10], 'released': True, 'hold': 5, 'required_hold': 5, 'success': True}
        data = {
            'schema_version': 1, 'pair_id': 'pair1', 'track': name,
            'archive_dir': str(self.root / 'archive'), 'case': self.case,
            'start_step': start, 'failure_step': failure,
            'max_teleop_steps': 150, 'task': 'prefilled', 'profile': 'basic',
            'source_state': [0.1] * 16,
            'right_arm_reference': applied[8:],
            'actions': [{'action_id': f'{name}-1', 'request': {'expected_step': start, 'steps': 1}, 'result': 'completed'}],
            'records': [{'action_id': f'{name}-1', 'before_step': start,
                         'before_state': [0.1] * 16, 'frame_dir': str(frame),
                         'requested_action': applied, 'applied_action': applied,
                         'left8_state': [0.1] * 8, 'left8_action': applied[:8],
                         'judge': judge}],
        }
        path = folder / 'trajectory.json'
        path.write_text(json.dumps(data), encoding='utf-8')
        return path

    @mock.patch('a3_teacher.teleop.Archive', FakeArchive)
    def test_valid_pair_recomputed_from_disk(self):
        a = self._trajectory('A', 200)
        b = self._trajectory('B', 50)
        result = audit_saved_pair(a, b)
        self.assertTrue(result['ok'])
        self.assertEqual(result['trajectory_count'], 2)
        self.assertTrue(result['program_audit']['A']['checks']['frame_integrity'])
        self.assertTrue(result['program_audit']['A']['checks']['left8_constant_right_arm'])

    @mock.patch('a3_teacher.teleop.Archive', FakeArchive)
    def test_missing_camera_fails_closed(self):
        a = self._trajectory('A', 200)
        b = self._trajectory('B', 50)
        (a.parent / 'frame' / 'right_wrist.png').unlink()
        result = audit_saved_pair(a, b)
        self.assertFalse(result['ok'])
        self.assertFalse(result['program_audit']['A']['checks']['frame_integrity'])

    @mock.patch('a3_teacher.teleop.Archive', FakeArchive)
    def test_duplicate_action_id_fails(self):
        a = self._trajectory('A', 200)
        b = self._trajectory('B', 50)
        data = json.loads(a.read_text(encoding='utf-8'))
        data['actions'].append(dict(data['actions'][0]))
        a.write_text(json.dumps(data), encoding='utf-8')
        result = audit_saved_pair(a, b)
        self.assertFalse(result['ok'])
        self.assertFalse(result['program_audit']['A']['checks']['action_idempotency'])

    @mock.patch('a3_teacher.teleop.Archive', FakeArchive)
    def test_right_arm_change_fails_left8_audit(self):
        a = self._trajectory('A', 200)
        b = self._trajectory('B', 50)
        data = json.loads(b.read_text(encoding='utf-8'))
        data['records'][0]['applied_action'][8] += 0.01
        b.write_text(json.dumps(data), encoding='utf-8')
        result = audit_saved_pair(a, b)
        self.assertFalse(result['ok'])
        self.assertFalse(result['program_audit']['B']['checks']['left8_constant_right_arm'])

    @mock.patch('a3_teacher.teleop.Archive', FakeArchive)
    def test_wrong_rewind_contract_fails(self):
        a = self._trajectory('A', 200)
        b = self._trajectory('B', 51)
        result = audit_saved_pair(a, b)
        self.assertFalse(result['ok'])
        self.assertFalse(result['program_audit']['rewind_contract'])

    @mock.patch('a3_teacher.teleop.Archive', FakeArchive)
    def test_safety_and_outside_activity_fail(self):
        a = self._trajectory('A', 200)
        b = self._trajectory('B', 50)
        data = json.loads(a.read_text(encoding='utf-8'))
        data['records'][0]['judge']['safety_reason'] = 'limit'
        data['records'][0]['judge']['outside_count'] = 1
        a.write_text(json.dumps(data), encoding='utf-8')
        result = audit_saved_pair(a, b)
        self.assertFalse(result['ok'])
        checks = result['program_audit']['A']['checks']
        self.assertFalse(checks['safety_clear'])
        self.assertFalse(checks['outside_clear'])

    @mock.patch('a3_teacher.teleop.Archive', FakeArchive)
    def test_misaligned_pre_action_step_fails(self):
        a = self._trajectory('A', 200)
        b = self._trajectory('B', 50)
        data = json.loads(a.read_text(encoding='utf-8'))
        data['records'][0]['before_step'] += 1
        a.write_text(json.dumps(data), encoding='utf-8')
        self.assertFalse(audit_saved_pair(a, b)['ok'])

    @mock.patch('a3_teacher.teleop.Archive', FakeArchive)
    def test_unreleased_or_partial_quota_fails(self):
        a = self._trajectory('A', 200)
        b = self._trajectory('B', 50)
        data = json.loads(a.read_text(encoding='utf-8'))
        data['records'][0]['judge'].update(released=False, target_counts=[5])
        a.write_text(json.dumps(data), encoding='utf-8')
        self.assertFalse(audit_saved_pair(a, b)['ok'])

    @mock.patch('a3_teacher.teleop.Archive', FakeArchive)
    def test_physics_failure_cannot_be_overridden_by_passed_flag(self):
        a = self._trajectory('A', 200)
        b = self._trajectory('B', 50)
        with mock.patch('a3_teacher.teleop._verify_physics', side_effect=ValueError('伪造裁判')):
            self.assertFalse(audit_saved_pair(a, b)['ok'])

    @mock.patch('a3_teacher.teleop.Archive', FakeArchive)
    def test_duplicate_state_action_trajectories_fail(self):
        a = self._trajectory('A', 200)
        b = self._trajectory('B', 50)
        left = json.loads(a.read_text(encoding='utf-8'))
        right = json.loads(b.read_text(encoding='utf-8'))
        right['records'][0]['applied_action'] = left['records'][0]['applied_action']
        right['records'][0]['left8_action'] = left['records'][0]['left8_action']
        b.write_text(json.dumps(right), encoding='utf-8')
        self.assertFalse(audit_saved_pair(a, b)['ok'])

    def test_malformed_audit_returns_rejection_not_exception(self):
        a = self.root / 'a.json'
        a.write_text('{"passed":true}', encoding='utf-8')
        self.assertFalse(audit_saved_pair(a, a)['ok'])


class FakeArray(list):
    def tolist(self):
        return list(self)


class FakeCourse:
    def __init__(self):
        self.ended = False
        self.calls = 0
        self.value = FakeArray([0.0] * 7 + [1.0] + [0.2] * 7 + [1.0])

    def command(self):
        return FakeArray(self.value)

    def body(self):
        return [0.1] * 16

    def save_frames(self, directory):
        from PIL import Image
        directory.mkdir(parents=True, exist_ok=True)
        for camera in ('front', 'left_wrist', 'right_wrist'):
            Image.new('RGB', (4, 4)).save(directory / f'{camera}.png')

    def step(self, action):
        self.calls += 1
        self.value = FakeArray(action)
        return self.value

    def snapshot(self):
        return {'safety_reason': None, 'outside_count': 0, 'target_counts': [10],
                'target_quotas': [10], 'released': True, 'hold': 5, 'required_hold': 5}

    def close(self):
        pass


class TeleopActionTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.service = TeleopService(self.root / 'archive', self.root / 'out')
        self.pair = '20261213_103700_123456_001'
        folder = self.root / 'out' / self.pair / 'A'
        folder.mkdir(parents=True)
        self.course = FakeCourse()
        self.track = _Track(self.pair, 'A', self.pair + '_A', folder, None,
                            200, 200, 150, 'prefilled', 'basic', {}, self.course)
        self.service._pairs[self.pair] = {'A': self.track}
        self.service._write_trajectory(self.track, {'actions': [], 'records': []})

    def tearDown(self):
        self.service.close()
        self.temp.cleanup()

    def test_duplicate_action_returns_receipt_without_advancing(self):
        request = dict(pair_id=self.pair, track='A', action_id='move1', expected_step=200,
                       steps=2, joint=1, delta_rad=0.01)
        first = self.service.act_submit(**request)
        second = self.service.act_submit(**request)
        self.assertEqual(first, second)
        self.assertEqual(self.course.calls, 2)
        rows = self.service._trajectory(self.track)['records']
        self.assertEqual([row['before_step'] for row in rows], [200, 201])
        self.assertEqual(rows[0]['left8_state'], [0.1] * 8)
        self.assertEqual(rows[0]['left8_action'], rows[0]['applied_action'][:8])

    def test_duplicate_action_with_changed_parameters_is_rejected(self):
        request = dict(pair_id=self.pair, track='A', action_id='move1', expected_step=200,
                       joint=1, delta_rad=0.01)
        self.service.act_submit(**request)
        with self.assertRaises(ValueError):
            self.service.act_submit(**{**request, 'delta_rad': 0.02})
        self.assertEqual(self.course.calls, 1)

    def test_unknown_tail_blocks_new_action_and_resume(self):
        trajectory = self.service._trajectory(self.track)
        trajectory['actions'] = [{'action_id': 'unknown', 'result': 'pending',
                                  'request': {'expected_step': 200, 'steps': 1}}]
        self.service._write_trajectory(self.track, trajectory)
        with self.assertRaises(ValueError):
            self.service.act_submit(self.pair, 'A', 'next', 200, hold=True)
        with self.assertRaises(ValueError):
            self.service.session_resume(self.pair, 'A')
        self.assertEqual(self.course.calls, 0)

    def test_invalid_translation_does_not_advance(self):
        for vector in ([6, 0, 0], [float('nan'), 0, 0], [1, 2], [0, 0, 0]):
            with self.assertRaises(ValueError):
                self.service.act_submit(self.pair, 'A', 'bad', 200, translation_mm=vector)
        self.assertEqual(self.course.calls, 0)

    def test_ended_environment_rejects_further_action(self):
        self.course.ended = True
        with self.assertRaises(ValueError):
            self.service.act_submit(self.pair, 'A', 'late', 200, hold=True)
        self.assertEqual(self.course.calls, 0)

    def test_receipt_remains_queryable_after_unknown_tail(self):
        trajectory = self.service._trajectory(self.track)
        trajectory['actions'] = [{'action_id': 'lost', 'result': 'pending',
                                  'request': {'expected_step': 200, 'steps': 1}}]
        self.service._write_trajectory(self.track, trajectory)
        self.track.course = None
        result = self.service.action_status(self.pair, 'A', 'lost')
        self.assertEqual(result['result'], 'unknown_tail')
        self.assertEqual(result['executed_steps'], 0)

    def test_load_pair_is_read_only_and_does_not_restore_physics(self):
        for name in ('A', 'B'):
            folder = self.root / 'out' / self.pair / name
            folder.mkdir(exist_ok=True)
            data = {'pair_id': self.pair, 'track': name, 'archive_dir': str(self.root / 'archive' / 'case'),
                    'case': {}, 'run_id': self.pair + '_' + name, 'start_step': 200 if name == 'A' else 50,
                    'failure_step': 200, 'max_teleop_steps': 150, 'task': 'prefilled',
                    'profile': 'basic', 'records': [], 'actions': []}
            (folder / 'trajectory.json').write_text(json.dumps(data), encoding='utf-8')
        other = TeleopService(self.root / 'archive', self.root / 'out')
        with mock.patch.object(other, '_archive', return_value=(None, {})), \
                mock.patch('a3_teacher.teleop._replay_archive') as replay:
            loaded = other.load_pair(self.pair)
            self.assertEqual(loaded['tracks']['B']['start_step'], 50)
            replay.assert_not_called()
        other.close()


if __name__ == '__main__':
    unittest.main()
