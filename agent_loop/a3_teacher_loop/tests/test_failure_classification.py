"""合成官方报告字段；不运行仿真或模型。"""
import pytest

from a3_teacher.failure_classification import classify_failure, SAFETY_REASONS


@pytest.mark.parametrize('reason,category', SAFETY_REASONS.items())
def test_specific_safety_reason(reason, category):
    assert classify_failure('2x5', {'success': False, 'safety_reason': reason}, True) == [
        dict(category=category, source='episode.safety_reason', evidence={'safety_reason': reason})]


@pytest.mark.parametrize('extra', [
    {}, {'score': 0, 'max_score': 10}, {'failure_reason': 'max_steps_exceeded'},
    {'failure_reason': 'environment_safety_terminated'}, {'safety_reason': 'unknown'},
    {'failure_class': 'slip_after_grasp'}, {'label': 'misplace_or_incomplete'},
    {'checks': [{'check': 'prefilled_preserved', 'status': 'failed'}]},
    {'unmet_success_conditions': ['count_fill']},
])
def test_no_inferred_or_self_reported_class(extra):
    assert classify_failure('2x5', dict(success=False, **extra)) == []


def test_official_scenario_checks_have_exact_evidence():
    episode = dict(success=False, failure_reason='max_steps_exceeded',
                   randomization={'scenario': {'prefilled_cookie_ids': [0, 1, 2, 3, 4]}},
                   scenario_metrics={'prefilled_remaining': 4,
                                     'cookies_outside_containers': 1, 'outside_cookie_ids': [2]})
    result = classify_failure('prefilled', episode)
    assert [r['category'] for r in result] == ['check.outside_containers', 'check.prefilled_not_preserved']
    assert result[1]['evidence']['prefilled_remaining'] == 4
    assert result[1]['evidence']['initial_source'] == 'episode.randomization.scenario.prefilled_cookie_ids'
    assert len(classify_failure('2x5', episode)) == 1
    assert classify_failure('prefilled', episode, True) == []
    episode['success'] = True
    assert classify_failure('prefilled', episode) == []


@pytest.mark.parametrize('metrics', [
    {'cookies_outside_containers': 1},
    {'cookies_outside_containers': True, 'outside_cookie_ids': [1]},
    {'cookies_outside_containers': 2, 'outside_cookie_ids': [1, 1]},
    {'cookies_outside_containers': 2, 'outside_cookie_ids': [1]},
    {'cookies_outside_containers': 1, 'outside_cookie_ids': [True]},
    {'prefilled_remaining': 0},
])
def test_missing_or_malformed_evidence_is_not_classified(metrics):
    assert classify_failure('prefilled', {'success': False, 'scenario_metrics': metrics}) == []
