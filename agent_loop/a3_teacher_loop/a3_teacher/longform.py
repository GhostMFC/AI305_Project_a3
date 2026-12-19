"""长回合重放与专家接管：从诊断档案回到某一控制步，再让课程专家接手。

重放只做物理，不渲染；每一步都核对本体状态与施加动作，偏差超出容差立即停下。
接管先按当前目标盒占用设置“预填槽位”，再跳过开局的托盒阶段；这是第 2 批的关口，
能否接住由实际回合结果回答，代码本身不预设结论。
"""

from __future__ import annotations

from pathlib import Path
import json

from .archive import Archive, ArchiveError


def _compare(actual, expected, label, tolerance):
    import numpy as np

    a, b = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
    if a.shape != b.shape or not a.size or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ArchiveError(f'{label} 的形状或数值无效')
    diff = float(np.max(np.abs(a - b)))
    if diff > tolerance:
        raise ArchiveError(f'{label} 偏差 {diff:g} 超出 {tolerance:g}')
    return diff


def replay_to(archive: Archive, step, check_every=250):
    """重放到 step（不含该步动作），返回 (course, 误差摘要)。调用方负责 close。"""
    from .backend import Course

    step = int(step)
    if not 0 <= step <= archive.last_step:
        raise ArchiveError(f'目标步 {step} 超出 0–{archive.last_step}')
    randomization = archive.result.get('randomization') or {}
    seed = int(archive.result.get('seed', archive.seed))
    options = randomization.get('reset_options')
    course = Course(seed, reset_options=options, render_cameras=False)
    metrics = {'body_max_abs_error': 0.0, 'applied_max_abs_error': 0.0,
               'checked_steps': [], 'target_step': step}
    try:
        for key in ('cookie_positions', 'cookie_quaternions',
                    'target_bin_position', 'source_bin_position'):
            if key in randomization:
                _compare(course.contract['layout'][key], randomization[key],
                         f'初态 {key}', 1e-8)
        rows = archive.iter_rows()
        for k in range(step):
            row = next(rows)
            metrics['body_max_abs_error'] = max(
                metrics['body_max_abs_error'],
                _compare(course.body(), row['observation_before']['observation.state'],
                         f'第 {k} 步本体', 1e-6))
            if course.ended:
                raise ArchiveError(f'重放在第 {k} 步提前结束')
            applied = course.step(row['applied_action'])
            metrics['applied_max_abs_error'] = max(
                metrics['applied_max_abs_error'],
                _compare(applied, row['applied_action'], f'第 {k} 步施加动作', 1e-10))
            if (k + 1) % max(1, int(check_every)) == 0 or k == step - 1:
                after = row['after']
                for key in ('success', 'cookies_in_target', 'cookies_in_source',
                            'safety_reason'):
                    if course.info.get(key) != after.get(key):
                        raise ArchiveError(f'第 {k} 步裁判字段 {key} 不一致')
                metrics['checked_steps'].append(k)
        if step:
            # 走完 step 个动作后，本体状态应等于 trace 第 step 行的动作前状态。
            final_row = next(rows)
            metrics['body_max_abs_error'] = max(
                metrics['body_max_abs_error'],
                _compare(course.body(), final_row['observation_before']['observation.state'],
                         f'第 {step} 步本体', 1e-6))
        return course, metrics
    except BaseException:
        course.close()
        raise


def archive_preflight(archive, step):
    """只重放历史前缀并验证接管状态，不执行任何专家动作。"""
    from a3_dual_arm_sim.controllers.course_expert import A3Course2x5Expert
    from .archive_gate import prepare

    course, metrics = replay_to(archive, step)
    try:
        _, state = prepare(archive, step, course, A3Course2x5Expert)
        return dict(ok=True, replay=metrics, gate=state, takeover=False, export=False,
                    diagnostic_only=True, approval_eligible=False)
    finally:
        course.close()


def scan_candidates(archive, max_count=9):
    """扫描整回合，找“入盒数等于已占槽位数”的中间状态。

    这个条件说明每块饼干都在槽位里，列计数不会超过 5。返回值同时给
    ``trace_step``（状态出现在第几步动作之后）和 ``takeover_step``（传给
    ``takeover`` 的步号，即 trace_step + 1）；同一入盒数保留机械臂离目标盒
    最远的一次，避免选到刚放完、手臂还压在盒子上方的状态。
    """
    max_count = int(max_count)
    if not 1 <= max_count <= 9:
        raise ArchiveError('入盒数上限必须在 1–9')
    first_target = None
    by_count = {}
    for step, row in enumerate(archive.iter_rows()):
        after = row['after']
        target = int(after.get('cookies_in_target') or 0)
        if target > 0 and first_target is None:
            first_target = step
        if not 0 < target <= max_count:
            continue
        occupied = [index for index, value in enumerate(after.get('target_slot_occupancy') or [])
                    if value is not None and int(value) >= 0]
        # 入盒数多于槽位数，说明有饼干堆在槽位外，不能保证每列不超过 5。
        if target != len(occupied):
            continue
        eefs = after.get('eef_positions') or []
        target_position = after.get('target_position') or []
        distance = None
        if eefs and target_position:
            distance = sum((float(a) - float(b)) ** 2
                           for a, b in zip(eefs[0], target_position)) ** 0.5
        item = by_count.get(target)
        if item is None:
            item = {'cookies_in_target': target, 'trace_step': step,
                    'takeover_step': step + 1, 'slot_indices': occupied,
                    'eef_to_target_m': distance, 'first_seen': step, 'last_seen': step,
                    'occurrences': 1}
            by_count[target] = item
        else:
            item['last_seen'] = step
            item['occurrences'] += 1
            # 选机械臂离目标盒最远的一次，给专家留出安全的重定位空间。
            if distance is not None and (item['eef_to_target_m'] is None
                                         or distance > item['eef_to_target_m']):
                item.update(trace_step=step, takeover_step=step + 1,
                            slot_indices=occupied, eef_to_target_m=distance)
    return {'archive': str(archive.directory), 'seed': archive.seed,
            'steps': archive.steps, 'first_target_step': first_target,
            'candidates': [by_count[key] for key in sorted(by_count)]}


def takeover(archive: Archive, step, max_steps=1500, output=None,
             skip_support=True, contact_guard=True, allow_infeasible=False, *, vision_work=None, side=None):
    """从诊断档案的 step 让 2×5 课程专家接手，记录每一步的相位与入盒数。"""
    step = int(step)
    max_steps = int(max_steps)
    if allow_infeasible:
        raise ArchiveError('禁止绕过档案一致性门禁')
    if max_steps < 1:
        raise ArchiveError('接管步数必须为正')
    if vision_work is None:
        raise ArchiveError('缺少视觉冻结账本，不执行专家动作')
    from .recovery_archive_vision import authorize_archive_point
    authorize_archive_point(archive, step, vision_work, side)
    from a3_dual_arm_sim.controllers.course_expert import A3Course2x5Expert
    from a3_dual_arm_sim.controllers.phases import CookiePhase
    course, replay_metrics = replay_to(archive, step)
    env = course.env
    try:
        from .archive_gate import prepare, physical_inventory
        expert, gate = prepare(archive, step, course, A3Course2x5Expert)
        current_target = len(gate['delivered'])
        # 学生回合里的盒子可能已经被托住，开局托盒阶段直接跳过。
        # 批式专家没有托盒控制器（box_support=None），它本来就从选饼干开始。
        if skip_support and expert.box_support is not None:
            expert.phase = CookiePhase.SELECT_COOKIE
            expert.phase_steps = 0
            expert.q_r_hold = env._last_applied_action[8:15].copy()
            expert.right_gripper = float(env._last_applied_action[15])
        if (contact_guard and expert.box_support is not None
                and not all(expert.box_support.contact_forces() > 0.1)):
            raise ArchiveError('右夹指当前没有托住盒子，接管会立即失败；加 --no-contact-guard 可强制尝试')
        timeline, target_counts = [], []
        for offset in range(max_steps):
            action = expert.act()
            applied = course.step(action)
            target = int(course.info.get('cookies_in_target') or 0)
            target_counts.append(target)
            if offset % 25 == 0 or expert.finished:
                timeline.append({'offset': offset, 'step': step + offset,
                                 'phase': expert.phase.name,
                                 'cookies_in_target': target,
                                 'success': bool(course.info.get('success'))})
            if course.ended or expert.finished:
                break
        final = physical_inventory(env)
        # DONE 只是控制器阶段。官方成功、物理数量、旧对象保留和释放缺一不可。
        success = (course.info.get('success') is True and not course.info.get('safety_reason')
                   and not getattr(env, '_safety_stop', False) and not final['contacts']
                   and course.info.get('cookies_in_target') == len(final['delivered']) == 10
                   and list(course.info.get('target_column_counts', ())) == final['columns'] == [5, 5]
                   and final['physical_ids'] == final['delivered']
                   and set(gate['delivered']) <= set(final['delivered']))
        result = {
            'archive': str(archive.directory), 'start_step': step,
            'steps_attempted': len(target_counts), 'max_steps': max_steps,
            # 历史逐列补空仅作诊断，即使官方成功也不是固定五块纠正数据。
            'gate': gate, 'final_inventory': final, 'export': False,
            'diagnostic_only': True, 'approval_eligible': False,
            'prefilled_slots': gate['occupied'],
            'needed_cookies': gate['needed'],
            'planned_batches': [len(item) for item in gate['planned_slots']],
            'target_columns_start': gate['columns'],
            'feasible': True,
            'cookies_in_target_start': current_target,
            'cookies_in_target_end': int(course.info.get('cookies_in_target') or 0),
            'success': success,
            'expert_phase_end': expert.phase.name,
            'expert_failure_reason': getattr(expert, 'failure_reason', None),
            'safety_reason': course.info.get('safety_reason'),
            'final_judge': {key: course.info.get(key) for key in
                            ('success', 'cookies_in_target', 'target_column_counts',
                             'exact_2x5_fill', 'unmet_success_conditions',
                             'success_hold_count', 'safety_reason')},
            'replay': replay_metrics, 'timeline': timeline,
        }
        if output is not None:
            path = Path(output)
            if path.resolve().is_relative_to(Path(archive.directory).resolve()):
                raise ArchiveError('禁止写入历史档案')
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('x', encoding='utf-8') as stream:
                json.dump(result, stream, indent=2, ensure_ascii=False)
            result['output'] = str(path)
        return result
    finally:
        course.close()


def check_diagnosis(archive: Archive, proposal, viewed_steps=None, *, observed=None, case=None):
    """校验长回合诊断 JSON：证据步、首次异常、动作窗口、分叉步。"""
    if not isinstance(proposal, dict):
        raise ArchiveError('诊断输入必须是 JSON 对象')
    case = archive.case if case is None else case
    if proposal.get('case', case) != case:
        raise ArchiveError('诊断案件与当前档案不一致')
    if observed is not None and observed.get('case') != case:
        raise ArchiveError('取证回执与当前案件不一致')
    required = ('assessment', 'evidence_steps', 'explanation')
    missing = [key for key in required if key not in proposal]
    if missing:
        raise ArchiveError(f'诊断缺少必填字段：{", ".join(missing)}')
    verdict = proposal['assessment']
    if verdict not in ('insufficient_evidence', 'no_anomaly_observed', 'suspected_anomaly'):
        raise ArchiveError('assessment 必须是 insufficient_evidence、no_anomaly_observed 或 suspected_anomaly')
    explanation = proposal['explanation']
    if not isinstance(explanation, str) or not explanation.strip() or len(explanation) > 2000:
        raise ArchiveError('explanation 必须是 1–2000 字的字符串')
    evidence = proposal['evidence_steps']
    last = archive.last_step
    if not isinstance(evidence, list) or not 1 <= len(evidence) <= 12:
        raise ArchiveError('需要 1–12 个证据帧')
    for step in evidence:
        if type(step) is not int or not 0 <= step <= last:
            raise ArchiveError(f'证据步 {step!r} 超出 0–{last}')
    if len(set(evidence)) != len(evidence):
        raise ArchiveError('evidence_steps 不得重复')
    if observed is not None:
        outside = sorted(set(evidence) - {frame['step'] for frame in observed['frames']})
        if outside:
            raise ArchiveError(f'证据步 {outside[:8]} 不在本次会话看过的帧里')
    elif viewed_steps is not None and set(evidence) - set(viewed_steps):
        raise ArchiveError('证据步不在所报帧里；自报帧仍不能证明实际投递')
    visible = proposal.get('first_visible_step')
    if verdict == 'suspected_anomaly' and visible is None:
        raise ArchiveError('疑似异常需要首次可见异常帧')
    if visible is not None:
        if type(visible) is not int or not 0 <= visible <= last:
            raise ArchiveError('first_visible_step 超出范围')
        if visible not in evidence or verdict != 'suspected_anomaly':
            raise ArchiveError('首次可见异常必须引用证据帧，且分类需为疑似异常')
    window = proposal.get('related_action_steps')
    if window is not None:
        if not isinstance(window, list) or len(window) != 2:
            raise ArchiveError('动作范围需为两个步号')
        start, end = window
        if (type(start) is not int or type(end) is not int
                or not 0 <= start <= end <= last):
            raise ArchiveError('动作范围的步号不合法')
        if observed is not None and set(range(start, end + 1)) - set(observed['action_steps']):
            raise ArchiveError('动作范围未在本次会话完整返回，请按 next_start 翻页')
    fork = proposal.get('branch_step')
    if fork is not None:
        if type(fork) is not int or not 0 <= fork <= last:
            raise ArchiveError('branch_step 超出范围')
        if fork not in evidence:
            raise ArchiveError('分叉步需要对应证据帧')
        if visible is not None and fork > visible:
            raise ArchiveError('分叉步不可晚于所述首次异常')
        if verdict != 'suspected_anomaly':
            raise ArchiveError('只有疑似异常才给分叉步')
    return {'archive': str(archive.directory), 'case': case, 'assessment': verdict,
            'evidence_steps': evidence, 'first_visible_step': visible,
            'related_action_steps': window, 'branch_step': fork,
            'explanation': explanation,
            'observed': observed,
            'binding_complete': (
                all(isinstance(case[key], str) and bool(case[key].strip())
                    for key in ('archive_id', 'checkpoint', 'task'))
                and all(type(case[key]) is int and case[key] >= minimum
                        for key, minimum in [('seed', 0), ('repeat', 1), ('attempt', 1)])),
            'reference_check': 'passed' if observed is not None else 'unverified'}
