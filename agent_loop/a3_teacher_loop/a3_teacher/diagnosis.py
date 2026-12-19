"""开发入口：核对教师诊断中的证据引用，按需执行分叉。"""
from pathlib import Path

from .service import Service, bounded_int, get, put


def apply_diagnosis(root, path, create_branch=False):
    service = Service(root)
    try:
        proposal = get(Path(path))
        if not isinstance(proposal, dict):
            raise ValueError('诊断输入必须是 JSON 对象')
        required = ('run_id', 'assessment', 'evidence_steps', 'explanation')
        missing = [key for key in required if key not in proposal]
        if missing:
            hint = '；请使用 assessment 字段' if 'assessment' in missing and 'diagnosis' in proposal else ''
            raise ValueError(f'诊断缺少必填字段：{", ".join(missing)}{hint}')
        verdict = proposal['assessment']
        if verdict not in ('insufficient_evidence', 'no_anomaly_observed', 'suspected_anomaly'):
            raise ValueError('assessment 必须是 insufficient_evidence、no_anomaly_observed 或 suspected_anomaly')
        explanation = proposal['explanation']
        if not isinstance(explanation, str) or not explanation.strip() or len(explanation) > 2000:
            raise ValueError('explanation 必须是 1–2000 字的 JSON 字符串')
        run_id = proposal['run_id']
        state, _ = service.call('session_status', {'run_id': run_id})
        if state['status'] != 'archived_student':
            raise ValueError('诊断入口仅接收已导入的学生档案')
        last = state['step']
        evidence = proposal['evidence_steps']
        if not isinstance(evidence, list) or not 1 <= len(evidence) <= 12:
            raise ValueError('需要 1–12 个证据帧')
        for step in evidence:
            bounded_int(step, 0, last)
        if len(set(evidence)) != len(evidence):
            raise ValueError('evidence_steps 不得重复')
        for step in evidence:
            _, images = service.call('inspect', {'run_id': run_id, 'step': step})
            if not all(image.is_file() for image in images):
                raise ValueError('证据帧不完整')
        visible = proposal.get('first_visible_step')
        if visible is not None and (bounded_int(visible, 0, last) not in evidence or verdict != 'suspected_anomaly'):
            raise ValueError('首次可见异常必须引用证据帧，且分类需为疑似异常')
        window = proposal.get('related_action_steps')
        if window is not None:
            if not isinstance(window, list) or len(window) != 2:
                raise ValueError('动作范围需为两个步号')
            start = bounded_int(window[0], 0, last - 1)
            bounded_int(window[1], start, last - 1)
        fork = proposal.get('branch_step')
        if fork is not None:
            bounded_int(fork, 0, last)
            if fork not in evidence or (visible is not None and fork > visible):
                raise ValueError('分叉步需要对应证据帧，且不可晚于所述首次异常')
        if create_branch and fork is None:
            raise ValueError('创建分支前需要给出 branch_step')
        result = {'run_id': run_id, 'evidence_steps': evidence, 'assessment': verdict,
                  'explanation': explanation, 'first_visible_step': visible,
                  'related_action_steps': window, 'branch_step': fork, 'reference_check': 'passed'}
        if create_branch:
            branch, _ = service.call('branch_create', {'run_id': run_id, 'step': fork})
            result['branch'] = branch
            result['verification'], _ = service.call('branch_verify', {'run_id': branch['run_id']})
            result['teammate_controller'] = 'unavailable'
        target = service._new_dir()
        put(target / 'diagnosis.json', result)
        return {**result, 'diagnosis_file': str(target / 'diagnosis.json')}
    finally:
        service.close()
