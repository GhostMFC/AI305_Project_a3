"""只用替身验证门禁，不创建仿真、视频或实验。"""

import sys
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np

from a3_teacher.archive import ArchiveError
from a3_teacher.archive_gate import prepare
from a3_teacher.longform import archive_preflight, takeover


class ArchiveGateTest(unittest.TestCase):
    def setUp(self):
        self.slots = [i // 2 if not i % 2 else -1 for i in range(10)]
        self.ids = set(range(5))
        self.info = dict(cookies_in_target=5, target_column_counts=[5, 0], required_cookies=10,
                         target_slot_occupancy=self.slots.copy(), success=False,
                         cookies_in_target_mask=[i in self.ids for i in range(15)])
        self.after = deepcopy(self.info)
        del self.after['target_column_counts']  # 旧档案无此字段
        self.archive = NS(row=Mock(return_value={'after': self.after}), directory='archive')
        self.env = NS(_cookie_bodies=range(15), _target_bin_body=50,
                      task_config=NS(required_cookies=10), cookie_positions=np.zeros((15, 3)),
                      TARGET_SLOTS_LOCAL=[(i % 2, i // 2) for i in range(10)],
                      privileged_cookie_in_target=self.ids.__contains__,
                      privileged_cookie_in_target_region=self.ids.__contains__,
                      privileged_cookie_in_source=lambda i: i not in self.ids,
                      privileged_cookie_in_slot=lambda i, j: self.slots[j] == i,
                      privileged_cookie_target_position=lambda i: [0, i],
                      privileged_left_finger_contacts=lambda i: (False, False),
                      privileged_right_finger_contacts=lambda i: (False, False),
                      target_column_counts=lambda mask: [5, sum(mask) - 5],
                      _target_slot_occupancy=lambda mask: self.slots)
        self.course = NS(env=self.env, ended=False, info=self.info, close=Mock(), step=Mock(),
                         contract={'layout': {'cookie_positions': np.zeros((15, 3))}})
        self.expert = NS(reset=Mock(), completed_cookie_indices=[], batch_index=0, batch_indices=[],
                         _course_plan=[(50, 1, (1, 3, 5, 7, 9))], num_batches=1,
                         box_support=None, finished=True, phase=NS(name='DONE'), act=Mock())
        self.factory = Mock(return_value=self.expert)
        self.modules = {'a3_dual_arm_sim.controllers.course_expert': NS(A3Course2x5Expert=self.factory),
                        'a3_dual_arm_sim.controllers.phases': NS(CookiePhase=NS())}

    def check(self):
        return prepare(self.archive, 2801, self.course, self.factory)

    def test_preflight_never_acts(self):
        with patch.dict(sys.modules, self.modules), patch('a3_teacher.longform.replay_to',
                                                         return_value=(self.course, {})):
            result = archive_preflight(self.archive, 2801)
        self.archive.row.assert_called_once_with(2800)
        self.assertFalse(result['takeover'] or result['export'])
        self.assertEqual(result['gate']['planned_slots'], [[1, 3, 5, 7, 9]])
        self.assertEqual(self.expert.completed_cookie_indices, list(range(5)))
        self.assertFalse(hasattr(self.env, 'scenario_metadata'))
        self.course.close.assert_called_once()
        self.expert.act.assert_not_called()
        self.course.step.assert_not_called()

    def test_judge_archive_and_physical_must_agree(self):
        for source in ('after', 'info'):
            for key, value in [('cookies_in_target', 6), ('target_column_counts', [4, 1]),
                               ('cookies_in_target_mask', [False] * 15),
                               ('target_slot_occupancy', [1, -1, 0, -1] + self.slots[4:]),
                               ('target_slot_occupancy', None)]:
                with self.subTest(source=source, key=key), patch.dict(getattr(self, source), {key: value}):
                    with self.assertRaises(ArchiveError):
                        self.check()
        self.factory.assert_not_called()

    def test_unscored_sixth_cookie_blocks_takeover(self):
        self.env.privileged_cookie_in_target_region = lambda i: i < 6
        with self.assertRaisesRegex(ArchiveError, '物理盒内'):
            self.check()

    def test_duplicate_missing_or_invalid_id_even_if_both_records_agree(self):
        for bad in (1, -1, 15, True, 0.1, -2):
            with self.subTest(bad=bad):
                self.slots[0] = bad
                self.after['target_slot_occupancy'] = self.info['target_slot_occupancy'] = self.slots
                with self.assertRaises(ArchiveError):
                    self.check()

    def test_held_or_high_objects(self):
        for side in ('left', 'right'):
            with patch.object(self.env, f'privileged_{side}_finger_contacts', lambda i: (i == 6, False)):
                with self.assertRaisesRegex(ArchiveError, '持物'):
                    self.check()
        self.env.cookie_positions[7, 2] = .05
        with self.assertRaisesRegex(ArchiveError, '高位'):
            self.check()

    def test_progress_conflict_or_bad_plan(self):
        for key, value in [('completed_cookie_indices', [5]), ('batch_indices', [5]), ('batch_index', 1),
                           ('num_batches', 2), ('_course_plan', []),
                           ('_course_plan', [(50, 1, (1, 3, 5, 7, 7))]),
                           ('_course_plan', [(50, 1, (1, 3, 5, 7, 9, 0))])]:
            with self.subTest(key=key), patch.object(self.expert, key, value):
                with self.assertRaises(ArchiveError):
                    self.check()
        self.expert.act.assert_not_called()

    def test_no_force_no_export_on_rejection(self):
        self.info['target_column_counts'] = [6, 0]
        with TemporaryDirectory() as root, patch.dict(sys.modules, self.modules), patch(
                'a3_teacher.longform.replay_to', return_value=(self.course, {})), patch(
                    'a3_teacher.recovery_archive_vision.authorize_archive_point'):
            for force in (False, True):
                with self.assertRaises(ArchiveError):
                    takeover(self.archive, 2801, output=Path(root) / 'receipt.json', allow_infeasible=force,
                             vision_work=root, side='far')
            self.assertEqual(list(Path(root).iterdir()), [])
        self.course.close.assert_called_once()
        self.expert.act.assert_not_called()

    def test_done_cannot_override_official_failure_or_overfill(self):
        for n, official, expected in ((10, False, False), (11, False, False), (11, True, False), (10, True, True)):
            with self.subTest(n=n, official=official), patch.dict(sys.modules, self.modules), patch(
                    'a3_teacher.longform.replay_to', return_value=(self.course, {})), patch(
                    'a3_teacher.recovery_archive_vision.authorize_archive_point'):
                self.ids.clear()
                self.ids.update(range(5))
                self.course.info = self.info
                def finish(_):
                    self.ids.update(range(n))
                    self.course.info = dict(success=official, cookies_in_target=n, target_column_counts=[5, n-5])
                self.course.step.side_effect = finish
                result = takeover(self.archive, 2801, vision_work='visual-fixture', side='far')
                self.assertEqual(result['expert_phase_end'], 'DONE')
                self.assertIs(result['success'], expected)
                self.assertFalse(result['export'] or result['approval_eligible'])
                self.assertTrue(result['diagnostic_only'])
