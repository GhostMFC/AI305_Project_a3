"""附加检查与配对判定的三条路径。"""
import json
import math
from pathlib import Path
import tempfile
import unittest

from a3_teacher.judge import extra_checks, paired_judgement, summarize_rows


def frame(step, positions=None, quaternions=None, mask=None, source=70, target=0):
    return {'step': step, 'after': {
        'cookie_positions': positions or [[0.1 + 0.05 * (i % 4), 0.2 + 0.01 * i, 0.77]
                                          for i in range(20)],
        'cookie_quaternions': quaternions or [[1.0, 0.0, 0.0, 0.0] for _ in range(20)],
        'cookies_in_target_mask': mask or [False] * 20,
        'cookies_in_source': source, 'cookies_in_target': target}}


class JudgeTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.temp.cleanup()

    def _trace(self, rows):
        path = Path(self.temp.name) / 'trace.jsonl'
        path.write_text('\n'.join(json.dumps(row) for row in rows) + '\n')
        return path

    def test_prefilled_preserved(self):
        mask0 = [True] * 5 + [False] * 15
        mask1 = [True] * 5 + [False] * 15
        path = self._trace([frame(0, mask=mask0), frame(1, mask=mask1)])
        result = extra_checks('prefilled', path)[0]
        self.assertEqual(result['status'], 'passed')

    def test_prefilled_lost(self):
        mask0 = [True] * 5 + [False] * 15
        mask1 = [True, True, True, True, False] + [False] * 15
        path = self._trace([frame(0, mask=mask0), frame(1, mask=mask1)])
        result = extra_checks('prefilled', path)[0]
        self.assertEqual(result['status'], 'failed')
        self.assertEqual(result['missing_ids'], [4])

    def test_lean_column(self):
        # 第 0 列倾角约 10 度，其余列直立；被计入的饼干都来自第 0 列。
        tilt = math.radians(10)
        quaternions = ([[math.cos(tilt / 2), math.sin(tilt / 2), 0, 0]] * 5
                       + [[1.0, 0, 0, 0]] * 15)
        positions = ([[0.10, 0.20 + 0.01 * i, 0.77] for i in range(5)]
                     + [[0.15 + 0.05 * (i % 3), 0.30 + 0.01 * i, 0.77]
                        for i in range(15)])
        mask1 = [True] * 5 + [False] * 15
        path = self._trace([frame(0, positions=positions, quaternions=quaternions),
                            frame(1, positions=positions, quaternions=quaternions,
                                  mask=mask1)])
        result = extra_checks('whole-row-lean', path)[0]
        self.assertEqual(result['status'], 'passed')

    def test_grasp_plan(self):
        rows = [frame(i, source=source) for i, source in
                enumerate([70, 70, 65, 65, 60, 60, 55, 55, 50])]
        path = self._trace(rows)
        result = extra_checks('2x10', path)[0]
        self.assertEqual(result['drops'], [5, 5, 5, 5])
        self.assertEqual(result['status'], 'passed')

    def test_rotated_uncovered(self):
        path = self._trace([frame(0)])
        result = extra_checks('rotated-target', path)[0]
        self.assertEqual(result['status'], 'uncovered')


def rows(successes, task='2x5', profile='basic'):
    return [{'seed': 22000 + i, 'valid': True, 'success': value,
             'steps': 500, 'cookies_in_target': 10 if value else 3,
             'task': task, 'profile': profile}
            for i, value in enumerate(successes)]


class PairTest(unittest.TestCase):
    criteria = {'min_pairs': 10, 'min_net_gain': 2, 'target_tasks': ['2x5/basic'],
                'regression_families': [{'name': '2x5/basic', 'tasks': ['2x5/basic'],
                                         'min_pairs': 5}]}

    def test_accept(self):
        parent = rows([True] * 8 + [False] * 2)
        child = rows([True] * 10)
        result = paired_judgement(parent, child, self.criteria)
        self.assertEqual(result['decision'], 'accept')
        self.assertEqual(result['cells']['child_only'], 2)

    def test_reject(self):
        parent = rows([True] * 10)
        child = rows([True] * 9 + [False])
        result = paired_judgement(parent, child, self.criteria)
        self.assertEqual(result['decision'], 'reject')

    def test_insufficient(self):
        parent = rows([True] * 5)
        child = rows([True] * 5)
        result = paired_judgement(parent, child, self.criteria)
        self.assertEqual(result['decision'], 'insufficient')

    def test_regression_blocks_accept(self):
        parent = rows([True] * 10)
        # 5 个新成功、6 个原成功丢失，净增为负。
        child = rows([True] * 4 + [False] * 6)
        result = paired_judgement(parent, child, self.criteria)
        self.assertEqual(result['decision'], 'reject')


class SummaryTest(unittest.TestCase):
    def test_summary_ignores_invalid(self):
        data = rows([True, False]) + [{'seed': 9, 'valid': False, 'success': True,
                                       'steps': 0, 'task': '2x5', 'profile': 'basic'}]
        result = summarize_rows(data)
        self.assertEqual(result['valid'], 2)
        self.assertEqual(result['invalid'], 1)
        self.assertEqual(result['successes'], 1)

    def test_repeated_runs_use_seed_rates(self):
        parent = [
            {'seed': 1, 'repeat': 1, 'valid': True, 'success': True,
             'steps': 6000, 'cookies_in_target': 10, 'task': '2x5', 'profile': 'basic'},
            {'seed': 1, 'repeat': 2, 'valid': True, 'success': False,
             'steps': 6000, 'cookies_in_target': 3, 'task': '2x5', 'profile': 'basic'},
        ]
        child = [
            {'seed': 1, 'repeat': 1, 'valid': True, 'success': True,
             'steps': 6000, 'cookies_in_target': 10, 'task': '2x5', 'profile': 'basic'},
            {'seed': 1, 'repeat': 2, 'valid': True, 'success': True,
             'steps': 6000, 'cookies_in_target': 10, 'task': '2x5', 'profile': 'basic'},
        ]
        criteria = {'min_pairs': 1, 'min_net_gain': 0.5,
                    'target_tasks': ['2x5/basic'], 'regression_families': []}
        result = paired_judgement(parent, child, criteria)
        self.assertEqual(result['decision'], 'accept')
        self.assertEqual(result['net_gain'], 0.5)
        self.assertEqual(result['cells']['both_success'], 1)
        self.assertEqual(result['cells']['child_only'], 1)

    def test_invalid_then_valid_not_listed(self):
        parent = [
            {'seed': 1, 'valid': False, 'success': False, 'steps': 0,
             'task': '2x5', 'profile': 'basic'},
            {'seed': 1, 'valid': True, 'success': True, 'steps': 6000,
             'cookies_in_target': 10, 'task': '2x5', 'profile': 'basic'},
        ]
        child = [{'seed': 1, 'valid': True, 'success': True, 'steps': 6000,
                  'cookies_in_target': 10, 'task': '2x5', 'profile': 'basic'}]
        criteria = {'min_pairs': 1, 'min_net_gain': 0,
                    'target_tasks': ['2x5/basic'], 'regression_families': []}
        result = paired_judgement(parent, child, criteria)
        self.assertEqual(result['invalid_parent'], [])
        self.assertEqual(result['common_seeds'], [1])

    def test_summary_per_seed_repeats(self):
        data = [
            {'seed': 1, 'repeat': 1, 'valid': True, 'success': True,
             'steps': 6000, 'cookies_in_target': 10, 'task': '2x5', 'profile': 'basic'},
            {'seed': 1, 'repeat': 2, 'valid': True, 'success': False,
             'steps': 6000, 'cookies_in_target': 4, 'task': '2x5', 'profile': 'basic'},
        ]
        result = summarize_rows(data)
        self.assertEqual(result['seeds'], 1)
        self.assertEqual(result['per_seed']['1']['runs'], 2)
        self.assertEqual(result['per_seed']['1']['success_rate'], 0.5)


if __name__ == '__main__':
    unittest.main()
