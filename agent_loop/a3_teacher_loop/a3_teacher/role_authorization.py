"""正式 manager 授权；可信证据全部由 Host 重建。"""
from __future__ import annotations

from pathlib import Path
from decimal import Decimal
import math

from . import course_decision, teacher_case
from .ledger import Ledger
from .role_access import RoleAccessError
from .failure_classification import CLASS_SOURCES


def diagnosis_triggers(panel, case=None):
    """仅使用宿主重算面板；缺明确分类时不启用四 seed 同类失败触发。"""
    if not isinstance(panel, dict) or panel.get('kind') != 'formal':
        return []
    triggers = []
    for name, drop in panel.get('old_group_drops', {}).items():
        if (type(drop) in (int, float) and math.isfinite(drop)
                and Decimal(str(drop)) > Decimal('.10')):
            triggers.append(dict(kind='old_group_regression', group=name, drop=drop))
    scenes = {}
    for group in panel.get('groups', {}).values():
        for row in group.get('results', []):
            if (row.get('valid') is not True or type(row.get('seq')) is not int
                    or row.get('checkpoint') != panel.get('latest_checkpoint')
                    or not isinstance(row.get('task'), str)
                    or not isinstance(row.get('profile'), str)):
                continue
            if case is not None and row['task'] != (case.get('archive_case') or {}).get('task'):
                continue
            key = (row['task'], row['profile'], row['checkpoint'])
            scenes.setdefault(key, {})[row['seq']] = row
    for (task, profile, checkpoint), rows in scenes.items():
        latest = sorted(rows.values(), key=lambda r: r['seq'])[-3:]
        if len(latest) == 3 and all(r.get('safety_termination') is True for r in latest):
            triggers.append(dict(kind='consecutive_safety', task=task, profile=profile,
                                 checkpoint=checkpoint, episode_seqs=[r['seq'] for r in latest]))
        failures = {}
        for row in rows.values():
            if type(row.get('seed')) is not int:
                continue
            classifications = row.get('failure_classifications')
            if not isinstance(classifications, list):
                continue
            for item in classifications:
                if not isinstance(item, dict):
                    continue
                category = item.get('category')
                if (not isinstance(category, str) or category not in CLASS_SOURCES
                        or item.get('source') != CLASS_SOURCES[category]
                        or not isinstance(item.get('evidence'), dict) or not item['evidence']):
                    continue
                failures.setdefault(category, {})[row['seq']] = dict(
                    seq=row['seq'], seed=row['seed'], source=item['source'],
                    evidence=item['evidence'])
        for category, evidence in sorted(failures.items()):
            seeds = sorted({item['seed'] for item in evidence.values()})
            if len(seeds) >= 4:
                triggers.append(dict(kind='same_failure_class', task=task, profile=profile,
                                     checkpoint=checkpoint, category=category, seeds=seeds,
                                     evidence=[evidence[seq] for seq in sorted(evidence)]))
    return triggers


def authorize_diagnosis(host, *, session_id, seq, node_id, contract_id,
                       case_id, authorization_id, decision_id):
    return _authorize(host, 'authorize_diagnosis', session_id=session_id, seq=seq,
                      node_id=node_id, contract_id=contract_id, case_id=case_id,
                      authorization_id=authorization_id, decision_id=decision_id)


def authorize_teleop(host, *, session_id, seq, node_id, contract_id,
                    case_id, authorization_id, decision_id):
    return _authorize(host, 'authorize_teleop', session_id=session_id, seq=seq,
                      node_id=node_id, contract_id=contract_id, case_id=case_id,
                      authorization_id=authorization_id, decision_id=decision_id)


def _authorize(host, action, *, session_id, seq, node_id, contract_id,
               case_id, authorization_id, decision_id):
    access = host.access
    access.authorize_tool(action, {})
    if access.role != 'manager' or access.preview_only:
        raise RoleAccessError('Only an active manager can authorize teacher work')
    if case_id != access.case_id:
        raise RoleAccessError('Case does not match the Host binding')
    if any(not isinstance(value, str) or not value.strip()
           for value in (case_id, authorization_id, decision_id)):
        raise RoleAccessError('Case, authorization and decision IDs must be nonempty strings')
    root = Path(access.experiment_root).resolve()
    identity = dict(session_id=session_id, seq=seq, node_id=node_id, contract_id=contract_id)
    with Ledger(root) as ledger:
        status = host.status_provider()
        access.require_submission(identity, status)
        if (status.get('blockers') or status.get('node_id') != node_id
                or status.get('contract_id') != contract_id
                or status.get('status_seq') != seq):
            raise RoleAccessError('Current status does not permit authorization')
        cases = ledger.find('teacher_case_registered', case_id=case_id)
        if len(cases) != 1:
            raise RoleAccessError('Authorization requires a unique registered case')
        case = cases[0]
        if (case.get('case_kind') != 'formal_failure' or case.get('node_id') != node_id
                or type(case.get('failure_seed')) is not int
                or not 24000 <= case['failure_seed'] <= 24999):
            raise RoleAccessError('Only a current-node formal failure case is allowed')
        panel = course_decision.build_panel(root, node_id=node_id)
        triggers = diagnosis_triggers(panel, case)
        if not triggers:
            raise RoleAccessError('No verified formal diagnosis trigger for this case')
        payload = course_decision.decide(
            status, panel, action='request_sol', decision_id=decision_id,
            stage=case['stage'], status_seq=seq, contract_id=contract_id)
        checkpoint = case.get('checkpoint')
        if (not isinstance(checkpoint, str) or not checkpoint
                or (root / checkpoint).resolve() != (root / panel['latest_checkpoint']).resolve()):
            raise RoleAccessError('Case must bind the latest formal checkpoint')
        if ledger.find('loop_decision', decision_id=decision_id) or any(
                ledger.find(event, authorization_id=authorization_id) for event in
                ('teacher_diagnosis_authorized', 'teacher_teleop_authorized')):
            raise RoleAccessError('Decision or authorization ID has already been used')
        budget = teacher_case.stage_budget(root, case['stage'])
        keys = (('diagnoses_remaining',) if action == 'authorize_diagnosis' else
                ('attempts_remaining', 'successful_teleops_remaining'))
        if any(budget[key] <= 0 for key in keys):
            raise RoleAccessError('Teacher stage budget is exhausted')
        diagnosis = None
        if action == 'authorize_teleop':
            for row in reversed(ledger.find('teacher_diagnosis_completed', case_id=case_id)):
                evidence = row.get('evidence', {})
                if (row.get('valid') is True and isinstance(evidence, dict)
                        and evidence.get('binding_complete') is True
                        and evidence.get('reference_check') == 'passed'
                        and evidence.get('assessment') != 'insufficient_evidence'
                        and isinstance(case.get('archive_case'), dict)
                        and evidence.get('case') == case['archive_case']
                        and ledger.find('teacher_diagnosis_authorized', case_id=case_id,
                                        authorization_id=row.get('authorization_id'))):
                    diagnosis = row
                    break
            if diagnosis is None:
                raise RoleAccessError('Teleop requires a valid diagnosis of this case')
        payload['action'] = action
        payload['session_id'] = session_id
        payload['evidence'].update(case_id=case_id, authorization_id=authorization_id,
                                   trigger_action='request_sol', diagnosis_triggers=triggers,
                                   teacher_budget=budget)
        if diagnosis is not None:
            payload['evidence']['diagnosis_id'] = diagnosis['diagnosis_id']
        # teacher_case 顶层授权函数会自行取锁，这里直接追加以避免嵌套锁。
        ledger.add('loop_decision', **payload)
        return ledger.add('teacher_diagnosis_authorized' if action == 'authorize_diagnosis'
                          else 'teacher_teleop_authorized', case_id=case_id,
                          authorization_id=authorization_id, manager_decision_id=decision_id)
