"""CPU-only handler tests with real Ledger validation and RoleAccess guards."""
import json
from types import SimpleNamespace

import pytest

from a3_teacher import course_decision, role_access, role_authorization as authorization
from a3_teacher.ledger import Ledger, read_ledger
from a3_teacher.role_access import RoleAccessError
from a3_teacher.role_host import Host
from a3_teacher.teacher_case import register_case


@pytest.fixture
def setup(tmp_path, monkeypatch):
    locked = []

    def flock(*args):
        assert not locked, 'nested Ledger lock'
        locked.append(True)

    original_close = Ledger.close

    def close(ledger):
        if getattr(ledger, '_lock', None) is not None:
            locked.pop()
        original_close(ledger)

    monkeypatch.setattr('a3_teacher.ledger.fcntl', SimpleNamespace(
        LOCK_EX=1, LOCK_NB=2, flock=flock))
    monkeypatch.setattr(Ledger, 'close', close)
    # Host/role_access/MCP integration belongs to the main agent.
    monkeypatch.setattr(role_access, '_MANAGER_TOOLS', role_access._MANAGER_TOOLS |
                        {'authorize_diagnosis', 'authorize_teleop'})
    monkeypatch.setattr('a3_teacher.course_node.validate_node_parent', lambda *a: {})
    checkpoint = tmp_path / 'checkpoint'
    checkpoint.mkdir()
    contract = dict(node_id='node', stage='S1-A', contract_id='contract',
                    parent_node_id=None, parent_experiment=None)
    (tmp_path / 'contract.json').write_text(json.dumps(contract), encoding='utf-8')
    with Ledger(tmp_path) as ledger:
        ledger.add('experiment_registered', purpose='test', contract='contract',
                   contract_path=str(tmp_path / 'contract.json'))
        ledger.add('node_created', **contract, contract='contract.json',
                   data_manifest='manifest.json', initial_checkpoint='checkpoint',
                   best_checkpoint=None, metrics={}, old_group_metrics={},
                   budget={'wall_hours': 8}, budget_used={})
    archive_case = dict(archive_id=str(tmp_path / 'archive'), checkpoint=str(checkpoint),
                        task='2x5', seed=24001, repeat=1, attempt=1)
    register_case(tmp_path, case_id='case', checkpoint=str(checkpoint),
                  case_kind='formal_failure', failure_seed=24001, archive_case=archive_case)
    host = Host({'access': dict(role='manager', session_id='session', provider='yundou-gpt',
                               model='gpt-6-astra', case_id='case', experiment_root=str(tmp_path),
                               node_id='node', contract_id='contract'),
                 'archive_root': str(tmp_path / 'archives'), 'output_root': str(tmp_path / 'out')})

    def status():
        assert locked
        return dict(status_seq=len(read_ledger(tmp_path)[0]), node_id='node',
                    contract_id='contract', blockers=[])

    monkeypatch.setattr(host, 'status_provider', status)
    panel = dict(kind='formal', stage='S1-A', node_id='node', contract_id='contract',
                 old_group_drops={'old': .11},
                 latest_checkpoint=str(checkpoint), status_latest_checkpoint=str(checkpoint),
                 latest_job_id='job', evaluation_seq=2,
                 budget=dict(used=1, limit=8, reserved_next_segment=1, reserved_evaluation=1),
                 groups={'new': dict(tasks=['2x5'], seeds=[22000], repeats=2, kind='new',
                                     perfect_rate=0, results=[dict(task='2x5', seed=22000,
                                     repeat=r, valid=True) for r in (1, 2)])})

    def build_panel(*args, **kwargs):
        assert locked
        return panel

    monkeypatch.setattr(course_decision, 'build_panel', build_panel)
    return SimpleNamespace(host=host, root=tmp_path, panel=panel, case=archive_case, locked=locked)


def args(setup, **changes):
    status = setup.host.status()
    return dict(session_id='session', seq=status['status_seq'], node_id='node',
                contract_id='contract', case_id='case', authorization_id='auth',
                decision_id='decision', **changes)


def test_manager_adjustment_is_for_a_new_contract_only(setup, monkeypatch):
    from a3_teacher import loop, mcp_server
    from a3_teacher.phase_config_20261215_2327 import phase_weights
    setup.panel['old_group_drops'] = {}
    monkeypatch.setattr(loop, 'build_panel', course_decision.build_panel)
    monkeypatch.setattr(loop, 'build_status', lambda *a, **kw: dict(
        setup.host.status_provider(), nodes=[dict(node_id='node', stage='S1-A')]))
    values = args(setup, action='continue')
    del values['authorization_id'], values['case_id']
    changes = dict(replay_ratio=0, phase_weights=dict(phase_weights(None), lift=4))
    values['training_overrides'] = changes
    mcp_server.validate('decide', values)
    row = setup.host.decide(**values)
    assert row['evidence']['training_overrides'] == changes
    with pytest.raises(RoleAccessError):
        setup.host.decide(**values)
    template = dict(stage='S1-A', training=dict(lr=.001))
    draft = course_decision.draft_training_contract(setup.root, decision_id='decision', template=template)
    assert draft['training'] == dict(lr=.001, **changes)
    assert template['training'] == dict(lr=.001)
    assert read_ledger(setup.root)[0][-1] == row
    setup.panel['latest_job_id'] = 'another-job'
    with pytest.raises(course_decision.DecisionError):
        course_decision.draft_training_contract(setup.root, decision_id='decision', template=template)


def test_diagnosis_writes_complete_decision_then_authorization(setup):
    values = args(setup)
    result = authorization.authorize_diagnosis(setup.host, **values)
    rows, _ = read_ledger(setup.root)
    decision = rows[-2]
    assert decision['event'] == 'loop_decision'
    assert decision['action'] == 'authorize_diagnosis'
    assert decision['status_seq'] == values['seq']
    assert decision['session_id'] == 'session'
    assert decision['contract_id'] == 'contract'
    assert decision['evidence']['case_id'] == 'case'
    assert decision['evidence']['panel'] == setup.panel
    assert 'request_sol' in decision['evidence']['allowed_actions']
    assert result == rows[-1]
    assert result['event'] == 'teacher_diagnosis_authorized'
    assert not any(r['event'] == 'teacher_teleop_authorized' for r in rows)
    with pytest.raises(RoleAccessError):
        authorization.authorize_diagnosis(setup.host, **values)
    assert len(read_ledger(setup.root)[0]) == len(rows)


@pytest.mark.parametrize('field,value', [('session_id', 'other'), ('seq', 1),
                                       ('node_id', 'other'), ('contract_id', 'other'),
                                       ('case_id', 'other')])
def test_identity_or_case_mismatch_writes_nothing(setup, field, value):
    values = args(setup)
    values[field] = value
    with pytest.raises(RoleAccessError):
        authorization.authorize_diagnosis(setup.host, **values)
    assert len(read_ledger(setup.root)[0]) == 3


def test_changed_ledger_rejects_status(setup):
    values = args(setup)
    with Ledger(setup.root) as ledger:
        ledger.add('loop_decision', node_id='node', decision_id='intervening',
                   action='stop_training', evidence={}, contract_check=True)
    with pytest.raises(RoleAccessError):
        authorization.authorize_diagnosis(setup.host, **values)
    assert len(read_ledger(setup.root)[0]) == 4


@pytest.mark.parametrize('extra', [{'passed': True}, {'panel': {}}, {'path': 'anything'}])
def test_model_cannot_supply_evidence(setup, extra):
    with pytest.raises(TypeError):
        authorization.authorize_diagnosis(setup.host, **args(setup), **extra)
    assert len(read_ledger(setup.root)[0]) == 3


@pytest.mark.parametrize('kind', ['historical', 'pilot', 'development'])
def test_nonformal_scope_rejected(setup, kind):
    register_case(setup.root, case_id='other', checkpoint=setup.case['checkpoint'],
                  case_kind=kind, failure_seed=22008)
    setup.host.access.case_id = 'other'
    values = args(setup)
    values['case_id'] = 'other'
    with pytest.raises(RoleAccessError, match='formal failure'):
        authorization.authorize_diagnosis(setup.host, **values)
    assert len(read_ledger(setup.root)[0]) == 4


def test_latest_checkpoint_required(setup):
    setup.panel['latest_checkpoint'] = setup.panel['status_latest_checkpoint'] = str(setup.root / 'new')
    with pytest.raises(RoleAccessError, match='latest formal checkpoint'):
        authorization.authorize_diagnosis(setup.host, **args(setup))
    assert len(read_ledger(setup.root)[0]) == 3


def test_request_sol_must_be_allowed(setup, monkeypatch):
    monkeypatch.setattr(course_decision, 'allowed_actions', lambda *a, **k: ('stop_training',))
    with pytest.raises(course_decision.DecisionError):
        authorization.authorize_diagnosis(setup.host, **args(setup))
    assert len(read_ledger(setup.root)[0]) == 3


def test_formal_panel_failure_is_closed(setup, monkeypatch):
    def fail(*a, **k):
        raise course_decision.DecisionError('missing actual reports')
    monkeypatch.setattr(course_decision, 'build_panel', fail)
    with pytest.raises(course_decision.DecisionError):
        authorization.authorize_diagnosis(setup.host, **args(setup))
    assert len(read_ledger(setup.root)[0]) == 3


def test_teleop_requires_separate_action_and_valid_case_diagnosis(setup, monkeypatch):
    authorization.authorize_diagnosis(setup.host, **args(setup))
    values = args(setup)
    values.update(authorization_id='teleop-auth', decision_id='teleop-decision')
    with pytest.raises(RoleAccessError, match='valid diagnosis'):
        authorization.authorize_teleop(setup.host, **values)
    # Use the actual Ledger diagnosis admission; only the archive observation is synthetic.
    from a3_teacher.archive_service import ArchiveService
    service = ArchiveService.__new__(ArchiveService)
    evidence = dict(binding_complete=True, reference_check='passed', case=setup.case)
    monkeypatch.setattr(service, 'op_diagnosis_check', lambda *a: (evidence, []))
    with Ledger(setup.root) as ledger:
        ledger.add('teacher_diagnosis_completed', case_id='case', diagnosis_id='diagnosis',
                   authorization_id='auth', valid=True, evidence=evidence, wall_seconds=0,
                   compute_seconds=0, diagnosis_service=service,
                   diagnosis_archive='archive', diagnosis_proposal={})
    values = args(setup)
    values.update(authorization_id='teleop-auth', decision_id='teleop-decision')
    result = authorization.authorize_teleop(setup.host, **values)
    rows, _ = read_ledger(setup.root)
    assert rows[-2]['action'] == 'authorize_teleop'
    assert rows[-2]['evidence']['diagnosis_id'] == 'diagnosis'
    assert result['event'] == 'teacher_teleop_authorized'


@pytest.mark.parametrize('key,handler', [('diagnoses_remaining', authorization.authorize_diagnosis),
                                       ('attempts_remaining', authorization.authorize_teleop),
                                       ('successful_teleops_remaining', authorization.authorize_teleop)])
def test_budget_exhaustion_writes_no_decision(setup, monkeypatch, key, handler):
    budget = dict(diagnoses_remaining=3, attempts_remaining=6, successful_teleops_remaining=2)
    budget[key] = 0
    monkeypatch.setattr(authorization.teacher_case, 'stage_budget', lambda *a: budget)
    with pytest.raises(RoleAccessError, match='budget'):
        handler(setup.host, **args(setup))
    assert len(read_ledger(setup.root)[0]) == 3


def test_duplicate_ids_cannot_leave_orphan_decision(setup):
    authorization.authorize_diagnosis(setup.host, **args(setup))
    values = args(setup)
    values['decision_id'] = 'new-decision'
    with pytest.raises(RoleAccessError, match='already been used'):
        authorization.authorize_diagnosis(setup.host, **values)
    assert len(read_ledger(setup.root)[0]) == 5


def test_preview_and_teacher_cannot_authorize(setup):
    values = args(setup)
    setup.host.access.preview_only = True
    with pytest.raises(RoleAccessError):
        authorization.authorize_diagnosis(setup.host, **values)
    setup.host.access.preview_only = False
    setup.host.access.role = 'teacher'
    with pytest.raises(RoleAccessError):
        authorization.authorize_diagnosis(setup.host, **values)
    assert len(read_ledger(setup.root)[0]) == 3


def test_no_trigger_rejects_even_when_request_sol_is_allowed(setup):
    setup.panel['old_group_drops'] = {}
    with pytest.raises(RoleAccessError, match='trigger'):
        authorization.authorize_diagnosis(setup.host, **args(setup))
    assert len(read_ledger(setup.root)[0]) == 3


@pytest.mark.parametrize('drop,expected', [(.1, False), (.1001, True),
                                         (float('nan'), False), (float('inf'), False)])
def test_regression_trigger_strict_threshold(setup, drop, expected):
    setup.panel['old_group_drops'] = {'old': drop}
    assert bool(authorization.diagnosis_triggers(setup.panel)) is expected


def test_safety_trigger_latest_three_same_scene_checkpoint(setup):
    setup.panel['old_group_drops'] = {}
    results = [dict(seq=i, task='2x5', profile='basic', checkpoint=setup.case['checkpoint'],
                    valid=True, safety_termination=True) for i in (1, 2, 3)]
    setup.panel['groups']['new']['results'] = results
    assert authorization.diagnosis_triggers(setup.panel, {'archive_case': setup.case}) == [
        dict(kind='consecutive_safety', task='2x5', profile='basic',
             checkpoint=setup.case['checkpoint'], episode_seqs=[1, 2, 3])]
    results.append(dict(results[-1], seq=4, safety_termination=False))
    assert authorization.diagnosis_triggers(setup.panel) == []
    results[-1]['valid'] = False
    assert authorization.diagnosis_triggers(setup.panel)
    results[0]['checkpoint'] = 'older-checkpoint'
    assert authorization.diagnosis_triggers(setup.panel) == []
    results[0]['checkpoint'] = setup.case['checkpoint']
    results[0]['profile'] = 'advanced'
    assert authorization.diagnosis_triggers(setup.panel) == []


def test_safety_trigger_cannot_cross_case_or_count_untrusted_failure_class(setup):
    setup.panel['old_group_drops'] = {}
    setup.panel['groups']['new']['results'] = [
        dict(seq=i, task='2x10', profile='basic', checkpoint=setup.case['checkpoint'],
             seed=24000+i, valid=True, safety_termination=True, failure_class='self-reported')
        for i in range(1, 5)]
    assert authorization.diagnosis_triggers(setup.panel, {'archive_case': setup.case}) == []
    for row in setup.panel['groups']['new']['results']:
        row['safety_termination'] = False
    assert authorization.diagnosis_triggers(setup.panel) == []


def classified_panel():
    from a3_teacher.failure_classification import classify_failure
    evidence = classify_failure('prefilled', dict(success=False, scenario_metrics={
        'cookies_outside_containers': 1, 'outside_cookie_ids': [7]}))
    results = [dict(seq=i, task='prefilled', profile='basic', checkpoint='ck',
                    seed=22000+i, valid=True, safety_termination=False,
                    failure_classifications=evidence) for i in range(1, 5)]
    return dict(kind='formal', latest_checkpoint='ck', groups={'new': {'results': results}})


def test_four_unique_seeds_with_sources_trigger():
    panel = classified_panel()
    triggers = authorization.diagnosis_triggers(panel)
    assert len(triggers) == 1
    assert triggers[0]['kind'] == 'same_failure_class'
    assert triggers[0]['category'] == 'check.outside_containers'
    assert triggers[0]['seeds'] == [22001, 22002, 22003, 22004]
    assert [e['seq'] for e in triggers[0]['evidence']] == [1, 2, 3, 4]
    panel['groups']['duplicate'] = panel['groups']['new']
    assert authorization.diagnosis_triggers(panel) == triggers


@pytest.mark.parametrize('change', [
    {'seed': 22001}, {'seed': True}, {'valid': False}, {'checkpoint': 'old'},
    {'task': '2x5'}, {'profile': 'advanced'}, {'failure_classifications': []},
    {'failure_classifications': [{'category': 'check.outside_containers', 'source': 'teacher', 'evidence': {'x': 1}}]},
    {'failure_classifications': [{'category': 'other', 'source': 'episode', 'evidence': {'x': 1}}]},
])
def test_four_seed_trigger_does_not_mix_identity_or_untrusted_classes(change):
    panel = classified_panel()
    panel['groups']['new']['results'][-1].update(change)
    assert authorization.diagnosis_triggers(panel) == []


def test_repeats_cannot_replace_fourth_seed_and_case_task_is_bound():
    panel = classified_panel()
    results = panel['groups']['new']['results']
    results.pop()
    results.extend(dict(results[0], seq=i, repeat=i, attempt=i) for i in (4, 5, 6))
    assert authorization.diagnosis_triggers(panel) == []
    assert authorization.diagnosis_triggers(classified_panel(), {'archive_case': {'task': '2x5'}}) == []
    panel = classified_panel()
    panel['kind'] = 'pilot'
    assert authorization.diagnosis_triggers(panel) == []
