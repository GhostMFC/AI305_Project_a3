import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from a3_teacher.archive import Archive, ArchiveError, discover, find_one
from a3_teacher.failure_pool import analyze, build_pool
from a3_teacher.longform import check_diagnosis


def make_row(step, target=0, source=80, gripper=1.0, cookie_z=None, success=False,
             occupancy=None, safety=None, eef=(0.0, 0.0, 0.8),
             target_position=(0.1, 0.2, 0.75)):
    positions = [[0.1 + i * 0.001, 0.2, 0.7685] for i in range(80)]
    if cookie_z is not None:
        for index, value in cookie_z.items():
            positions[index][2] = value
    return {
        'step': step,
        'observation_before': {'observation.state': [0.1] * 16,
                               'observation.velocity': [0.0] * 16},
        'raw_action': [0.0] * 16,
        'processed_action': [0.0] * 16,
        'applied_action': [0.0] * 7 + [gripper] + [0.0] * 7 + [1.0],
        'after': {
            'cookies_in_target': target,
            'cookies_in_source': source,
            'cookies_in_target_mask': [i < target for i in range(80)],
            'target_slot_occupancy': occupancy or [-1] * 10,
            'success': success,
            'safety_reason': safety,
            'unmet_success_conditions': [] if success else ['count_fill', 'hold_steps'],
            'cookie_positions': positions,
            'cookie_quaternions': [[0.0, 0.0, 0.0, 1.0]] * 80,
            'eef_positions': [list(eef), [0.0, 0.0, 0.8]],
            'target_position': list(target_position),
        },
    }


def write_archive(root, rows, result=None):
    root.mkdir(parents=True)
    with (root / 'trace.jsonl').open('w', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row) + '\n')
    (root / 'result.json').write_text(json.dumps(result or {
        'seed': 22000, 'success': rows[-1]['after']['success'], 'steps': len(rows),
        'failure_reason': 'max_steps_exceeded',
        'randomization': {'protocol': 'course-v1', 'task_instruction': 'Fill the target box.'},
    }), encoding='utf-8')
    return root


class ArchiveTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_index_summary_and_actions(self):
        rows = [make_row(step, target=min(step // 5, 3), gripper=1.0 if step % 10 else 0.0)
                for step in range(30)]
        path = write_archive(self.root / 'diag', rows)
        archive = Archive(path)
        self.assertEqual(archive.steps, 30)
        self.assertEqual(archive.last_step, 29)
        summary = archive.summary()
        self.assertEqual(summary['cookies_in_target_final'], 3)
        self.assertEqual(summary['cookies_in_target_max'], 3)
        self.assertEqual(summary['first_target_step'], 5)
        self.assertTrue(summary['missing_cameras'])
        page = archive.actions(start=5, limit=3)
        self.assertEqual([row['step'] for row in page['rows']], [5, 6, 7])
        self.assertEqual(page['next_start'], 8)

    def test_discontinuous_steps_rejected(self):
        rows = [make_row(0), make_row(2)]
        path = write_archive(self.root / 'bad', rows)
        with self.assertRaises(ArchiveError):
            Archive(path).steps

    def test_step_out_of_range(self):
        path = write_archive(self.root / 'diag', [make_row(0), make_row(1)])
        with self.assertRaises(ArchiveError):
            Archive(path).row(5)

    def test_view_without_video_is_explicit(self):
        path = write_archive(self.root / 'diag', [make_row(0), make_row(1)])
        with self.assertRaises(ArchiveError) as caught:
            Archive(path).view(start=0, stop=1)
        self.assertIn('录像', str(caught.exception))

    def test_view_rejects_too_many_frames(self):
        path = write_archive(self.root / 'diag', [make_row(0), make_row(1)])
        with self.assertRaises(ArchiveError):
            Archive(path).view(start=0, stop=1, max_frames=20)

    def test_discover_and_traversal(self):
        write_archive(self.root / 'a' / 'seed_1', [make_row(0)])
        write_archive(self.root / 'b' / 'seed_2', [make_row(0)])
        found = discover(self.root)
        self.assertEqual(len(found), 2)
        from a3_teacher.archive import find_one
        with self.assertRaises(ArchiveError):
            find_one(self.root, '../outside')

    def test_same_leaf_cache_does_not_mix_original_and_rerecord(self):
        from a3_teacher.archive_service import ArchiveService
        for name, target in [('original', 5), ('rerecord', 0)]:
            write_archive(self.root / name / 'seed_22008', [make_row(0, target=target)])
        service = ArchiveService(self.root, self.root / 'cache')
        first = service._archive('original/seed_22008')
        second = service._archive('rerecord/seed_22008')
        class Image:
            def __init__(self, value):
                self.value = value
            def save(self, path):
                path.write_bytes(self.value)
        def decode(archive, camera, steps):
            return {step: Image(archive.directory.parent.name.encode()) for step in steps}
        with patch.object(Archive, '_decode', decode):
            a = first.view(0, 0)['images'][0]
            b = second.view(0, 0)['images'][0]
            self.assertNotEqual(a, b)
            self.assertEqual(Path(a).read_bytes(), b'original')
            self.assertEqual(Path(b).read_bytes(), b'rerecord')
            self.assertEqual(first.view(0, 0)['images'][0], a)
        self.assertEqual(first.summary()['cookies_in_target_final'], 5)
        self.assertEqual(second.summary()['cookies_in_target_final'], 0)
        self.assertIs(service._archive('original/./seed_22008'), first)
        self.assertEqual(sorted(p.name for p in first.directory.iterdir()), ['result.json', 'trace.jsonl'])

    def test_cache_cannot_write_inside_archive(self):
        path = write_archive(self.root / 'diag', [make_row(0)])
        with self.assertRaises(ArchiveError):
            Archive(path, cache_root=path / 'cache')._cache_dir('front')


class FailurePoolTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def analyze(self, rows, result=None):
        return analyze(Archive(write_archive(self.root / 'diag', rows, result)))

    def test_regressed(self):
        rows = [make_row(step, target=min(step // 4, 5)) for step in range(40)]
        rows += [make_row(step, target=2) for step in range(40, 60)]
        self.assertEqual(self.analyze(rows).label, 'regressed')

    def test_slip_after_grasp(self):
        rows = []
        for step in range(60):
            z = 0.82 if 20 <= step < 35 else 0.7685
            rows.append(make_row(step, gripper=0.0 if step >= 15 else 1.0,
                                 cookie_z={3: z}))
        self.assertEqual(self.analyze(rows).label, 'slip_after_grasp')

    def test_no_grasp_attempt(self):
        rows = [make_row(step) for step in range(30)]
        self.assertEqual(self.analyze(rows).label, 'no_grasp_attempt')

    def test_success_and_pool_skips_it(self):
        rows = [make_row(step, target=10, success=True) for step in range(10)]
        self.assertEqual(self.analyze(rows).label, 'success')
        path = write_archive(self.root / 'ok', rows)
        pool = self.root / 'pool.jsonl'
        summary = build_pool([Archive(path)], pool)
        self.assertEqual(summary['episodes'], 0)
        self.assertFalse(pool.read_text().strip())

    def test_pool_keeps_separate_attempts_with_same_seed(self):
        archives = [Archive(write_archive(self.root / name / 'seed_22008', [make_row(0)]))
                    for name in ('original', 'rerecord')]
        output = self.root / 'pool.jsonl'
        self.assertEqual(build_pool(archives, output, min_steps=1)['episodes'], 2)
        records = [json.loads(line) for line in output.read_text().splitlines()]
        self.assertNotEqual(records[0]['case']['archive_id'], records[1]['case']['archive_id'])


class LongformCandidatesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_picks_farthest_arm_and_adds_one_to_step(self):
        rows = [make_row(step) for step in range(10)]
        for step in range(10, 15):
            # 第 13 步手臂离目标盒最远，应作为该入盒数的代表状态。
            eef = (0.3, 0.3, 0.8) if step == 13 else (0.1, 0.2, 0.8)
            rows.append(make_row(step, target=4, occupancy=[0, 2, 4, 6], eef=eef))
        archive = Archive(write_archive(self.root / 'diag', rows))
        from a3_teacher.longform import scan_candidates
        result = scan_candidates(archive)
        self.assertEqual(len(result['candidates']), 1)
        item = result['candidates'][0]
        self.assertEqual(item['cookies_in_target'], 4)
        self.assertEqual(item['trace_step'], 13)
        self.assertEqual(item['takeover_step'], 14)
        self.assertEqual(item['first_seen'], 10)
        self.assertEqual(item['last_seen'], 14)
        self.assertEqual(item['occurrences'], 5)
        self.assertGreater(item['eef_to_target_m'], 0.2)

    def test_rejects_cookie_outside_slots_and_full_box(self):
        rows = [
            make_row(0),
            make_row(1, target=5, occupancy=[0, 2, 4, 6]),   # 5 块只有 4 个槽位
            make_row(2, target=10, occupancy=list(range(10))),  # 满盒
        ]
        archive = Archive(write_archive(self.root / 'diag', rows))
        from a3_teacher.longform import scan_candidates
        result = scan_candidates(archive)
        self.assertEqual(result['candidates'], [])


class ArchiveServiceTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        write_archive(self.root / 'exam' / 'seed_22000', [make_row(step) for step in range(20)])

    def tearDown(self):
        self.tmp.cleanup()

    def test_list_summary_actions(self):
        from a3_teacher.archive_service import ArchiveService
        service = ArchiveService(self.root, self.root / 'cache')
        listed, images = service.call('archive_list', {})
        self.assertEqual(len(listed['archives']), 1)
        self.assertEqual(images, [])
        archive = listed['archives'][0]['archive']
        summary, _ = service.call('archive_summary', {'archive': archive})
        self.assertEqual(summary['steps'], 20)
        actions, _ = service.call('archive_actions', {'archive': archive, 'limit': 2})
        self.assertEqual(len(actions['rows']), 2)

    def test_traversal_rejected(self):
        from a3_teacher.archive_service import ArchiveService
        service = ArchiveService(self.root, self.root / 'cache')
        with self.assertRaises(ArchiveError):
            service.call('archive_summary', {'archive': '../outside'})

    def test_single_archive_uses_service_cache_root(self):
        # 单档案看图必须使用 --output-root 下的缓存，不能落到用户主目录。
        from a3_teacher.archive_service import ArchiveService
        service = ArchiveService(self.root, self.root / 'cache')
        archive = service._archive('exam/seed_22000')
        self.assertEqual(archive.cache_root, (self.root / 'cache').resolve())

    def test_diagnosis_check_accepts_json_string(self):
        from a3_teacher.archive_service import ArchiveService
        service = ArchiveService(self.root, self.root / 'cache')
        proposal = json.dumps({'assessment': 'no_anomaly_observed',
                               'evidence_steps': [1, 2], 'explanation': '正常。'})
        self.return_frames(service, [1, 2])
        result, _ = service.call('diagnosis_check', {'archive': 'exam/seed_22000', 'proposal': proposal})
        self.assertEqual(result['reference_check'], 'passed')
        self.assertFalse(result['binding_complete'])

    def return_frames(self, service, steps, archive='exam/seed_22000'):
        result = {'camera': 'front', 'steps': steps, 'images': ['frame.png'] * len(steps)}
        with patch.object(Archive, 'view', return_value=result):
            return service.op_archive_view(archive)

    def test_self_report_other_case_and_other_session_rejected(self):
        from a3_teacher.archive_service import ArchiveService
        service = ArchiveService(self.root, self.root / 'cache')
        proposal = {'assessment': 'no_anomaly_observed', 'evidence_steps': [1], 'explanation': '正常。'}
        with self.assertRaises(ArchiveError):
            service.op_diagnosis_check('exam/seed_22000', proposal, viewed_steps=[1])
        self.return_frames(service, [1])
        write_archive(self.root / 'other' / 'seed_22000', [make_row(i) for i in range(3)])
        with self.assertRaises(ArchiveError):
            service.op_diagnosis_check('other/seed_22000', proposal, viewed_steps=[1])
        fresh = ArchiveService(self.root, self.root / 'cache')
        with self.assertRaises(ArchiveError):
            fresh.op_diagnosis_check('exam/seed_22000', proposal, viewed_steps=[1])

    def test_delivery_confirmation_and_action_page_gap(self):
        from a3_teacher.archive_service import ArchiveService
        service = ArchiveService(self.root, self.root / 'cache', defer_delivery=True)
        proposal = {'assessment': 'suspected_anomaly', 'evidence_steps': [1],
                    'first_visible_step': 1, 'branch_step': 1,
                    'related_action_steps': [0, 2], 'explanation': '待核对。'}
        payload, _ = self.return_frames(service, [1])
        with self.assertRaises(ArchiveError):
            service.op_diagnosis_check('exam/seed_22000', proposal)
        service.confirm_delivery(payload)
        actions, _ = service.op_archive_actions('exam/seed_22000', 0, 2)
        service.confirm_delivery(actions)
        with self.assertRaises(ArchiveError):
            service.op_diagnosis_check('exam/seed_22000', proposal)
        actions, _ = service.op_archive_actions('exam/seed_22000', 2, 1)
        service.confirm_delivery(actions)
        result, _ = service.op_diagnosis_check('exam/seed_22000', proposal)
        self.assertEqual(result['observed']['frames'], [{'camera': 'front', 'step': 1}])
        self.assertEqual(result['observed']['action_intervals'], [[0, 1], [2, 2]])
        service.confirm_delivery(actions)
        self.assertEqual(len(result['observed']['action_steps']), 3)

    def test_trusted_case_binding_and_wrong_proposal(self):
        from a3_teacher.archive_service import ArchiveService
        binding = {'checkpoint': 'ckpt-1094', 'task': '2x5/basic',
                   'seed': 22000, 'repeat': 2, 'attempt': 1}
        service = ArchiveService(self.root, self.root / 'cache',
                                 cases={'exam/seed_22000': binding})
        self.return_frames(service, [1])
        proposal = {'assessment': 'no_anomaly_observed', 'evidence_steps': [1], 'explanation': '正常。'}
        result, _ = service.op_diagnosis_check('exam/seed_22000', proposal)
        self.assertTrue(result['binding_complete'])
        self.assertEqual(result['case']['checkpoint'], 'ckpt-1094')
        proposal['case'] = {**result['case'], 'attempt': 2}
        with self.assertRaises(ArchiveError):
            service.op_diagnosis_check('exam/seed_22000', proposal)
        bad = ArchiveService(self.root, self.root / 'cache',
                             cases={'exam/seed_22000': {**binding, 'seed': 1}})
        with self.assertRaises(ArchiveError):
            bad.op_archive_summary('exam/seed_22000')

    def test_sparse_view_and_zoom_record_actual_camera_steps(self):
        from a3_teacher.archive_service import ArchiveService
        service = ArchiveService(self.root, self.root / 'cache')
        self.return_frames(service, [0, 19])
        proposal = {'assessment': 'no_anomaly_observed', 'evidence_steps': [10],
                    'explanation': '正常。'}
        with self.assertRaises(ArchiveError):
            service.op_diagnosis_check('exam/seed_22000', proposal, viewed_steps=list(range(20)))
        with patch.object(Archive, 'zoom', return_value={
                'camera': 'right_wrist', 'step': 10, 'image': 'zoom.png'}):
            service.op_archive_zoom('exam/seed_22000', 10, camera='right_wrist')
        result, _ = service.op_diagnosis_check('exam/seed_22000', proposal)
        self.assertIn({'camera': 'right_wrist', 'step': 10}, result['observed']['frames'])


class DiagnosisCheckTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.archive = Archive(write_archive(Path(self.tmp.name) / 'diag',
                                             [make_row(step) for step in range(50)]))

    def tearDown(self):
        self.tmp.cleanup()

    def test_valid_proposal(self):
        proposal = {'assessment': 'suspected_anomaly', 'evidence_steps': [10, 20, 30],
                    'explanation': '夹爪闭合后饼干没有离开源盒。',
                    'first_visible_step': 20, 'related_action_steps': [18, 22],
                    'branch_step': 10}
        observed = {'case': self.archive.case,
                    'frames': [{'camera': 'front', 'step': step} for step in [10, 20, 30]],
                    'action_steps': list(range(18, 23))}
        result = check_diagnosis(self.archive, proposal, observed=observed)
        self.assertEqual(result['reference_check'], 'passed')
        self.assertEqual(check_diagnosis(self.archive, proposal, viewed_steps=[10, 20, 30])
                         ['reference_check'], 'unverified')

    def test_evidence_must_be_viewed(self):
        proposal = {'assessment': 'no_anomaly_observed', 'evidence_steps': [10],
                    'explanation': '没有看到异常。'}
        with self.assertRaises(ArchiveError):
            check_diagnosis(self.archive, proposal, viewed_steps=[11])

    def test_branch_rules(self):
        base = {'assessment': 'suspected_anomaly', 'evidence_steps': [10, 20],
                'explanation': '异常。', 'first_visible_step': 10}
        with self.assertRaises(ArchiveError):          # 分叉步不在证据帧里
            check_diagnosis(self.archive, {**base, 'branch_step': 15})
        with self.assertRaises(ArchiveError):          # 分叉步晚于首次异常
            check_diagnosis(self.archive, {**base, 'branch_step': 20})
        with self.assertRaises(ArchiveError):          # 非疑似异常不能给分叉步
            check_diagnosis(self.archive, {'assessment': 'no_anomaly_observed',
                                           'evidence_steps': [10], 'explanation': '正常。',
                                           'branch_step': 10})

    def test_evidence_limit(self):
        proposal = {'assessment': 'no_anomaly_observed',
                    'evidence_steps': list(range(13)), 'explanation': '无异常。'}
        with self.assertRaises(ArchiveError):
            check_diagnosis(self.archive, proposal)


if __name__ == '__main__':
    unittest.main()
