import unittest

from a3_teacher.judge import episode_metrics, summarize_rows


class QuotaMetricsTest(unittest.TestCase):
    def test_official_success_and_quota_are_independent(self):
        result = episode_metrics('2x5', {'success': False, 'cookies_in_target': 10})
        self.assertTrue(result['perfect'])
        self.assertFalse(result['official_success'])
        self.assertFalse(episode_metrics('2x5', {'success': True, 'cookies_in_target': 9})['perfect'])

    def test_prefill_counts_total_not_new_score(self):
        result = episode_metrics('prefilled', {'success': True, 'score': 5, 'max_score': 5,
            'cookies_in_target': 5, 'scenario_metrics': {'target_counts': [10]}})
        self.assertTrue(result['perfect'])
        self.assertEqual(result['final_in_box'], 10)
        self.assertEqual(result['official_score'], 5)
        self.assertFalse(episode_metrics('prefilled', {'success': True, 'score': 5})['quota_checked'])

    def test_two_boxes_each_quota_and_safety(self):
        self.assertFalse(episode_metrics('two-boxes', {
            'scenario_metrics': {'target_counts': [6, 4]}})['perfect'])
        result = episode_metrics('2x10-whole-row-lean', {
            'success': True, 'cookies_in_target': 20}, True)
        self.assertTrue(result['official_success'])
        self.assertFalse(result['success'])
        self.assertFalse(result['perfect'])
        summary = summarize_rows([{'valid': True, 'seed': 22000, 'task': '2x10-whole-row-lean',
            'profile': 'basic', 'cookies_in_target': 20, 'safety_termination': True, **result}])
        self.assertEqual(summary['valid'], 1)
        self.assertEqual(summary['successes'], 0)


if __name__ == '__main__':
    unittest.main()
