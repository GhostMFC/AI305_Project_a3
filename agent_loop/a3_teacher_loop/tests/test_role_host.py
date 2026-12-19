import pytest

from a3_teacher import role_host
from a3_teacher.role_access import RoleAccessError


def config(tmp_path, role='teacher'):
    return {'access': {'role': role, 'session_id': 'session', 'provider': 'yundou-gpt',
                      'model': 'gpt-6.3-astra' if role == 'teacher' else 'gpt-6-astra',
                      'case_id': 'case', 'experiment_root': str(tmp_path),
                      'node_id': 'node', 'contract_id': 'contract', 'archive': 'one'},
            'cases': {'one': {'case_id': 'case'}, 'other': {'case_id': 'other'}},
            'archive_root': str(tmp_path / 'archives'), 'output_root': str(tmp_path / 'out')}


def test_host_exposes_only_bound_case_and_handlers(tmp_path):
    host = role_host.Host(config(tmp_path))
    assert set(host.cases) == {'one'}
    assert 'case_id' not in host.cases['one']
    assert set(host.handlers) == {'read_file', 'write_proposal'}
    assert host.teleop is None
    assert not (tmp_path / 'out').exists()


def test_training_suggestion_is_case_advice_only(tmp_path):
    import json
    from pathlib import Path
    from a3_teacher import mcp_server
    from a3_teacher.phase_config_20261215_2327 import phase_weights
    cfg = config(tmp_path)
    cfg['access']['proposal_root'] = tmp_path / 'advice'
    teacher = role_host.Host(cfg)
    suggestion = dict(phase_weights=dict(phase_weights(None), pick=5), replay_ratio=.65)
    args = dict(name='case_20261215_2331.json', text='抓取失败', training_suggestion=suggestion)
    mcp_server.validate('write_proposal', args)
    result = teacher.write_proposal(**args)
    proposal = json.loads(Path(result['path']).read_text(encoding='utf-8'))
    assert proposal['case_id'] == 'case' and proposal['training_suggestion'] == suggestion
    assert not (tmp_path / 'events.jsonl').exists()
    assert not {'decide', 'submit'} & teacher.handlers.keys()
    with pytest.raises(RoleAccessError):
        role_host.Host(config(tmp_path, 'manager')).write_proposal(**args)
    cfg['access']['preview_only'] = True
    with pytest.raises(RoleAccessError):
        role_host.Host(cfg).write_proposal(**args)
    with pytest.raises(ValueError):
        mcp_server.validate('write_proposal', dict(args, training_overrides=suggestion))


def test_training_adjustments_reject_unapproved_values():
    from a3_teacher.course_decision import training_adjustments, DecisionError
    from a3_teacher.phase_config_20261215_2327 import phase_weights
    for value in (False, 0, -1, float('nan'), float('inf'), '5'):
        with pytest.raises(DecisionError):
            training_adjustments({'phase_weights': dict(phase_weights(None), lift=value)})
    for bad in ({}, {'phase_weights': None}, {'phase_weights': {'pick': 2}}, {'lr': 0.01},
                {'replay_ratio': False}, {'replay_ratio': .65}):
        with pytest.raises(DecisionError):
            training_adjustments(bad, stage='S1-A')


def test_manager_does_not_need_a_teacher_archive(tmp_path):
    cfg = config(tmp_path, 'manager')
    cfg.pop('cases')
    cfg['access']['archive'] = None
    assert role_host.Host(cfg).cases == {}


def test_host_rejects_cross_case_and_unapproved_pair(tmp_path, monkeypatch):
    cfg = config(tmp_path)
    cfg['cases']['one']['case_id'] = 'other'
    with pytest.raises(RoleAccessError):
        role_host.Host(cfg)
    cfg = config(tmp_path)
    cfg['access']['teleop_pair_ids'] = ['pair']
    monkeypatch.setattr(role_host, 'read_ledger', lambda root: ([], {}))
    with pytest.raises(RoleAccessError):
        role_host.Host(cfg)


def test_submit_without_atomic_guard_never_starts_training(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(role_host.training_job, 'submit', lambda root, **kwargs: calls.append(kwargs))
    cfg = config(tmp_path, 'manager')
    cfg['allow_training_submit'] = True
    host = role_host.Host(cfg)
    with pytest.raises(RoleAccessError, match='role_guard'):
        host.submit(session_id='session', seq=1, node_id='node', contract_id='contract')
    assert calls == []


def test_default_manager_cannot_submit_training(tmp_path):
    host = role_host.Host(config(tmp_path, 'manager'))
    assert 'submit' not in host.handlers
    with pytest.raises(RoleAccessError, match='未授权'):
        host.submit(session_id='session', seq=1, node_id='node', contract_id='contract')


def test_recovery_only_accepts_host_target_and_locked_identity(tmp_path, monkeypatch):
    cfg = config(tmp_path, 'manager')
    cfg['recovery_targets'] = {'next': {'contract_path': 'frozen.json', 'experiment_root': 'next'}}
    host = role_host.Host(cfg)
    with pytest.raises(RoleAccessError, match='预先冻结'):
        host.authorize_recovery(session_id='session', seq=1, node_id='node', contract_id='contract',
                                action='rollback', decision_id='d', target_id='arbitrary/path')
    def authorize(root, **kwargs):
        assert kwargs['child_contract_path'] == 'frozen.json'
        kwargs['role_guard']()
    monkeypatch.setattr(role_host.loop, 'authorize_recovery', authorize)
    monkeypatch.setattr(host, 'status_provider', lambda: {})
    with pytest.raises(RoleAccessError, match='先执行 status'):
        host.authorize_recovery(session_id='session', seq=1, node_id='node', contract_id='contract',
                                action='rollback', decision_id='d', target_id='next')


def test_teacher_file_handler_is_bounded(tmp_path):
    evidence = tmp_path / 'evidence.txt'
    evidence.write_text('visible', encoding='utf-8')
    cfg = config(tmp_path)
    cfg['access']['evidence_files'] = [str(evidence)]
    host = role_host.Host(cfg)
    assert host.handlers['read_file'](str(evidence)) == {'text': 'visible'}
    with pytest.raises(RoleAccessError):
        host.handlers['read_file'](str(tmp_path / 'other'))


def test_decide_checks_and_writes_inside_same_lock(tmp_path, monkeypatch):
    active = []
    writes = []

    class FakeLedger:
        def __init__(self, root):
            pass

        def __enter__(self):
            active.append(True)
            return self

        def __exit__(self, *args):
            active.pop()

        def add(self, event, **payload):
            assert active
            writes.append((event, payload))
            return payload

    from a3_teacher import course_decision
    monkeypatch.setattr(role_host, 'Ledger', FakeLedger)
    status = {'status_seq': 3, 'node_id': 'node', 'contract_id': 'contract'}

    def build_status(*args, **kwargs):
        assert active
        return status.copy()

    monkeypatch.setattr(role_host.loop, 'build_status', build_status)
    monkeypatch.setattr(course_decision, 'build_panel', lambda *a, **kw: {}, raising=False)
    monkeypatch.setattr(role_host.loop, 'decide', lambda *a, **kw: {'decision_id': kw['decision_id']})
    host = role_host.Host(config(tmp_path, 'manager'))
    host.status()
    kwargs = dict(session_id='session', seq=3, node_id='node', contract_id='contract',
                  action='stop', decision_id='d1')
    host.decide(**kwargs)
    assert writes == [('loop_decision', {'decision_id': 'd1'})]
    with pytest.raises(RoleAccessError):
        host.decide(**kwargs)
    assert len(writes) == 1


def test_launch_rejects_dsh_even_with_missing_config():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location('launch_role', Path(__file__).parents[1] / 'dsh_bundle/launch_role.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with pytest.raises(SystemExit) as error:
        module.main(['--config', 'missing.json', '--mode', 'dsh'])
    assert error.value.code == 2


def test_receipt_is_not_a_model_tool_and_cannot_overlap_proposals(tmp_path):
    cfg = config(tmp_path)
    cfg['access']['proposal_root'] = str(tmp_path)
    with pytest.raises(RoleAccessError):
        role_host.Host(cfg)
    host = role_host.Host(config(tmp_path))
    assert 'record_model_response' not in host.handlers
    with pytest.raises(RoleAccessError):
        host.record_model_response({'id': 'call-1', 'model': 'sol', 'choices': [{}]})
    assert not host.receipt_root.exists()
