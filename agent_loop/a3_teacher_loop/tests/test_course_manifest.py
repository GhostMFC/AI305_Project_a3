"""课程 manifest 的结构与路径核验。"""
import tempfile
import unittest
from pathlib import Path

from a3_teacher.course_manifest import ManifestError, validate_manifest


class CourseManifestTest(unittest.TestCase):
    def test_valid_minimal_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            manifest = {'schema_version': 1, 'manifest_id': 'm1', 'episodes': [
                {'stage': 'S1-A', 'source': '845', 'path': temp,
                 'episode_count': 845, 'frame_count': 459177}]}
            self.assertIs(validate_manifest(manifest), manifest)

    def test_rejects_bad_stage_and_missing_path(self):
        base = {'schema_version': 1, 'manifest_id': 'm1', 'episodes': [
            {'stage': 'A1', 'source': 'old', 'path': 'absent',
             'episode_count': 1, 'frame_count': 2}]}
        with self.assertRaises(ManifestError):
            validate_manifest(base, check_paths=False)

    def test_training_manifest_requires_the_exact_cumulative_sources(self):
        from a3_teacher.course_manifest import validate_course_sources

        old = {'stage': 'S1-A', 'source': '845', 'path': 'a3-cookie-multi-tasks',
               'episode_count': 845, 'frame_count': 459177}
        basic5 = {'stage': 'S1-B', 'source': 'formal_2x5_basic',
                  'path': 'formal_2x5_basic_left8', 'episode_count': 10, 'frame_count': 4239}
        basic10 = {'stage': 'S1-B', 'source': 'formal_2x10_basic',
                   'path': 'formal_2x10_basic_left8', 'episode_count': 10, 'frame_count': 9918}
        manifest = {'schema_version': 1, 'manifest_id': 'real', 'episodes': [old, basic5, basic10]}
        validate_course_sources(manifest, 'S1-B')
        validate_course_sources({**manifest, 'episodes': [old]}, 'S1-A')
        for entries, stage in (
            ([old, basic5], 'S1-B'),
            ([basic5, basic10], 'S1-B'),
            ([old, basic5, basic10], 'S1-A'),
            ([old, basic5, basic10], 'S2'),
            ([old, {**basic5, 'stage': 'S1-A'}, basic10], 'S1-B'),
            ([old, {**basic5, 'source': 'pilot_2x5_basic'}, basic10], 'S1-B'),
            ([old, {**basic5, 'path': 'pilot_2x5_basic_left8'}, basic10], 'S1-B'),
            ([old, {**basic5, 'path': 'formal_2x5_basic'}, basic10], 'S1-B'),
            ([old, {**basic5, 'frame_count': 4240}, basic10], 'S1-B'),
        ):
            with self.subTest(entries=entries, stage=stage), self.assertRaises(ManifestError):
                validate_course_sources({**manifest, 'episodes': entries}, stage)

    def test_s3_and_s4_preserve_the_complete_approved_base(self):
        from a3_teacher.course_manifest import _FORMAL_FRAMES, validate_course_sources

        old = {'stage': 'S1-A', 'source': 'Eter0109/a3-cookie-multi-tasks',
               'path': 'a3-cookie-multi-tasks', 'episode_count': 845, 'frame_count': 459177}
        self.assertEqual({stage: (len(sources), sum(sources.values()))
                          for stage, sources in _FORMAL_FRAMES.items()},
                         {'S1-B': (2, 14157), 'S2': (4, 28242), 'S3': (16, 149906)})
        manifest = {'episodes': [old]}
        for stage, sources in _FORMAL_FRAMES.items():
            manifest['episodes'].extend(
                {'stage': stage, 'source': source, 'path': f'{source}_left8',
                 'episode_count': 10, 'frame_count': frames} for source, frames in sources.items())
            validate_course_sources(manifest, stage)
        with self.assertRaisesRegex(ManifestError, 'S4'):
            validate_course_sources(manifest, 'S4')
        correction = {'stage': 'S4', 'source': 'sol-correction', 'path': 'sol-correction',
                      'episode_count': 2, 'frame_count': 200}
        manifest['episodes'].append(correction)
        with self.assertRaisesRegex(ManifestError, 'teacher_approval'):
            validate_course_sources(manifest, 'S4')
        for source, path in [('pilot_2x5_basic', 'pilot_2x5_basic_left8'),
                             ('sol-correction', 'smoke_2x5_basic_left8'),
                             ('sol-correction', 'formal_2x5_basic')]:
            manifest['episodes'][-1] = {**correction, 'source': source, 'path': path}
            with self.subTest(source=source, path=path), self.assertRaises(ManifestError):
                validate_course_sources(manifest, 'S4')

    def test_rejects_duplicate_source(self):
        row = {'stage': 'S1-B', 'source': 'basic', 'path': '.',
               'episode_count': 20, 'frame_count': 100}
        manifest = {'schema_version': 1, 'manifest_id': 'm1', 'episodes': [row, dict(row)]}
        with self.assertRaises(ManifestError):
            validate_manifest(manifest, check_paths=False)

    def test_opt_in_standard48_supplement_pack_preserves_stage_isolation(self):
        from a3_teacher.course_manifest import _FORMAL_FRAMES, _SUPPLEMENT_PACKS, validate_course_sources

        old = {'stage': 'S1-A', 'source': 'Eter0109/a3-cookie-multi-tasks',
               'path': 'a3-cookie-multi-tasks', 'episode_count': 845, 'frame_count': 459177}
        s1b_base = [{'stage': 'S1-B', 'source': s, 'path': f'{s}_left8',
                     'episode_count': 10, 'frame_count': f}
                    for s, f in _FORMAL_FRAMES['S1-B'].items()]
        s1b_supp = [{'stage': 'S1-B', 'source': s, 'path': f'{s}_left8',
                     'episode_count': ep, 'frame_count': f}
                    for s, (ep, f) in _SUPPLEMENT_PACKS['formal_standard48_v1']['S1-B'].items()]
        s2_base = [{'stage': 'S2', 'source': s, 'path': f'{s}_left8',
                    'episode_count': 10, 'frame_count': f}
                   for s, f in _FORMAL_FRAMES['S2'].items()]
        s2_supp = [{'stage': 'S2', 'source': s, 'path': f'{s}_left8',
                    'episode_count': ep, 'frame_count': f}
                   for s, (ep, f) in _SUPPLEMENT_PACKS['formal_standard48_v1']['S2'].items()]

        # 未显式声明 supplement_packs 时，补充来源不得静默混入正式清单。
        with self.assertRaises(ManifestError):
            validate_course_sources({'episodes': [old, *s1b_base, *s1b_supp]}, 'S1-B')
        # S1-A 不得挂补充包。
        with self.assertRaises(ManifestError):
            validate_course_sources({'supplement_packs': ['formal_standard48_v1'], 'episodes': [old]}, 'S1-A')
        # 未知或重复补充包被拒绝。
        for bad_packs in (['unknown_pack'], ['formal_standard48_v1', 'formal_standard48_v1']):
            with self.assertRaises(ManifestError):
                validate_manifest({'schema_version': 1, 'manifest_id': 'm', 'supplement_packs': bad_packs,
                                   'episodes': [{**old, 'path': '.'}]}, check_paths=False)

        s1b_manifest = {'schema_version': 1, 'manifest_id': 's1b_supp',
                        'supplement_packs': ['formal_standard48_v1'],
                        'episodes': [old, *s1b_base, *s1b_supp]}
        validate_manifest(s1b_manifest, check_paths=False)
        validate_course_sources(s1b_manifest, 'S1-B')
        # S1-B 清单不能提前混入 S2 的 medium/advanced 补充回合。
        with self.assertRaises(ManifestError):
            validate_course_sources({**s1b_manifest, 'episodes': [*s1b_manifest['episodes'], s2_supp[0]]}, 'S1-B')

        s2_manifest = {**s1b_manifest, 'manifest_id': 's2_supp',
                       'episodes': [*s1b_manifest['episodes'], *s2_base, *s2_supp]}
        validate_course_sources(s2_manifest, 'S2')


if __name__ == '__main__':
    unittest.main()
