import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from a3_teacher.development_gate import main, plan


def payload():
    return {'protocol': {'contract_id': 'frozen-1', 'panel_id': 'short-1', 'code_version': '20261212',
                         'scene_version': 'v1', 'dataset_id': 'data-1', 'effective_precision': 'fp32',
                         'device': 'cuda', 'render': 'egl', 'seeds': [22000, 22001],
                         'n_action_steps': 50, 'num_steps': 25, 'inference_seed': 'episode_seed',
                         'diagnostic_mode': 'off', 'diagnostic_selection': []},
            'parent': {'checkpoint_id': 'parent-1', 'processor_id': 'processor-1'},
            'candidate': {'checkpoint_id': 'candidate-1', 'processor_id': 'processor-1'}}


def fill(data, *, count=4, successes=0, safety=0):
    for request in plan(data)['requests']:
        role = request['role']
        rows = []
        for i, key in enumerate(request['pairs']):
            success = role == 'candidate' and i < successes
            stopped = role == 'candidate' and successes <= i < successes + safety
            rows.append({**key, 'valid': True, 'success': success, 'safety_termination': stopped,
                         'attempt': 1, 'steps': 400 if success or stopped else 1500,
                         'cookies_in_target': 10 if success else count if role == 'candidate' else 3,
                         'diagnostic_recorded': False, 'report_id': f'{role}/{i}'})
        data[f'{role}_cache'] = {'identity': request['identity'], 'rows': rows}
    return data


class GateTest(unittest.TestCase):
    def test_read_only_cli_prepares_missing_pairs(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'input.json'
            path.write_text(json.dumps(payload()), encoding='utf-8')
            output = io.StringIO()
            with contextlib.redirect_stdout(output), mock.patch('subprocess.Popen') as start:
                main([str(path)])
            result = json.loads(output.getvalue())
            self.assertEqual(result['decision'], 'insufficient_evidence')
            self.assertEqual(len(result['requests']), 2)
            self.assertFalse(result['launch_authorized'])
            self.assertFalse(result['official_marks'])
            self.assertFalse(result['official_accounting'])
            self.assertEqual(list(path.parent.iterdir()), [path])
            start.assert_not_called()

    def test_requires_all_matched_valid_pairs_and_reuses_existing_pairs(self):
        data = fill(payload())
        row = data['candidate_cache']['rows'][-1]
        row['valid'] = False
        result = plan(data)
        self.assertEqual(result['decision'], 'insufficient_evidence')
        self.assertNotIn('short_metrics', result)
        self.assertEqual([r['role'] for r in result['requests']], ['candidate'])
        self.assertEqual(result['requests'][0]['pairs'], [
            {'seed': 22001, 'repeat': 2, 'inference_seed': 1022001}])

    def test_changed_identity_or_malformed_valid_rows_require_review(self):
        for variant in ('precision', 'duplicate', 'steps', 'diagnostics', 'checkpoint', 'processor', 'repeat'):
            with self.subTest(variant=variant):
                data = copy.deepcopy(fill(payload()))
                rows = data['candidate_cache']['rows']
                if variant == 'precision': data['protocol']['effective_precision'] = 'bf16'
                if variant == 'duplicate': rows.append({**rows[0], 'attempt': 2})
                if variant == 'steps': rows[0]['steps'] = 1200
                if variant == 'diagnostics': data['protocol']['diagnostic_mode'] = 'all'
                if variant == 'checkpoint': data['candidate']['checkpoint_id'] = 'candidate-2'
                if variant == 'processor': data['candidate']['processor_id'] = 'processor-2'
                if variant == 'repeat': rows[0]['inference_seed'] += 1
                result = plan(data)
                self.assertTrue(result['cache_errors'])
                self.assertEqual(result['requests'], [])

    def test_tie_regression_and_added_safety_do_not_escalate(self):
        for options in ({'count': 3}, {'count': 0, 'successes': 1}, {'count': 5, 'safety': 1}):
            self.assertEqual(plan(fill(payload(), **options))['decision'], 'do_not_escalate')
        data = fill(payload(), count=5)
        data['parent_cache']['rows'][0].update(success=True, steps=400, cookies_in_target=10)
        self.assertEqual(plan(data)['decision'], 'do_not_escalate')

    def test_overflow_keeps_raw_count_without_inflating_progress(self):
        data = fill(payload(), count=11)
        result = plan(data)
        self.assertEqual(result['short_metrics']['candidate']['total_cookies_in_target'], 44)
        self.assertEqual(result['short_metrics']['candidate']['mean_normalized_target_count'], 1)
        self.assertEqual(result['short_metrics']['candidate']['successes'], 0)
        for row in data['parent_cache']['rows']:
            row['cookies_in_target'] = 10
        self.assertEqual(plan(data)['decision'], 'do_not_escalate')

    def test_new_safety_case_blocks_even_when_safety_total_matches(self):
        data = fill(payload(), safety=1)
        data['parent_cache']['rows'][1].update(safety_termination=True, steps=50)
        result = plan(data)
        self.assertEqual(result['new_safety_cases'], [[22000, 1]])
        self.assertEqual(result['decision'], 'do_not_escalate')

    def test_positive_short_requires_separate_complete_full_development_clearance(self):
        data = fill(payload(), successes=1)
        result = plan(data)
        self.assertEqual(result['decision'], 'prepare_full_development_review')
        self.assertEqual(result['short_metrics']['candidate']['success_rate'], 0.25)
        self.assertEqual(result['short_metrics']['candidate']['mean_normalized_target_count'], 0.55)
        data['full_development_review'] = {'identities': result['identities'], 'status': 'cleared',
                                            'evidence_id': 'external-review', 'panel_complete': False,
                                            'contract_criteria_met': True}
        self.assertEqual(plan(data)['decision'], 'prepare_full_development_review')
        data['full_development_review']['panel_complete'] = True
        result = plan(data)
        self.assertEqual(result['decision'], 'prepare_confirmation_review')
        self.assertFalse(result['launch_authorized'])
        self.assertTrue(result['requests'][0]['requires_mainline_contract'])
        data['full_development_review']['status'] = 'rejected'
        self.assertEqual(plan(data)['decision'], 'full_development_rejected')

    def test_confirmation_seeds_cannot_be_used_in_screen(self):
        data = payload()
        data['protocol']['seeds'] = [22100]
        with self.assertRaises(ValueError):
            plan(data)
