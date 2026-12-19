"""从宿主验证过的官方回合报告提取明确失败，不推测控制原因。"""
from __future__ import annotations


SAFETY_REASONS = {
    'non-finite simulator state': 'safety.non_finite_state',
    'joint velocity exceeded safety threshold': 'safety.joint_velocity',
    'simulator instability: object velocity exceeded threshold': 'safety.object_velocity',
}
CLASS_SOURCES = {
    **{category: 'episode.safety_reason' for category in SAFETY_REASONS.values()},
    'check.outside_containers': 'episode.scenario_metrics.cookies_outside_containers',
    'check.prefilled_not_preserved': 'episode.scenario_metrics.prefilled_remaining',
}


def classify_failure(task, episode, safety=False):
    """返回 [{category, source, evidence}]；输入必须由宿主从官方报告读取。

    不接受模型分类、失败池标签或任意 checks 列表。来源字段用于追溯，
    不是认证标记；调用方负责报告身份、有效性和文件访问边界。
    """
    if (not isinstance(episode, dict) or not isinstance(task, str)
            or episode.get('success') is not False):
        return []
    result = []
    reason = episode.get('safety_reason')
    if safety is True and isinstance(reason, str) and reason in SAFETY_REASONS:
        category = SAFETY_REASONS[reason]
        result.append(dict(category=category, source=CLASS_SOURCES[category],
                           evidence={'safety_reason': reason}))
    # 安全中断的末态不是完整任务终态，只保留具体安全原因。
    if safety is True or reason or episode.get('safety_termination'):
        return result
    metrics = episode.get('scenario_metrics')
    if not isinstance(metrics, dict):
        return result
    count = metrics.get('cookies_outside_containers')
    ids = metrics.get('outside_cookie_ids')
    if (type(count) is int and count > 0 and isinstance(ids, list)
            and all(type(i) is int and i >= 0 for i in ids)
            and len(set(ids)) == len(ids) == count):
        category = 'check.outside_containers'
        result.append(dict(category=category, source=CLASS_SOURCES[category],
                           evidence={'cookies_outside_containers': count,
                                     'outside_cookie_ids': list(ids)}))
    randomization = episode.get('randomization')
    scenario = randomization.get('scenario') if isinstance(randomization, dict) else None
    prefilled = scenario.get('prefilled_cookie_ids') if isinstance(scenario, dict) else None
    remaining = metrics.get('prefilled_remaining')
    if (task in ('prefilled', 'variable-prefill') and isinstance(prefilled, list)
            and prefilled and all(type(i) is int and i >= 0 for i in prefilled)
            and len(set(prefilled)) == len(prefilled)
            and type(remaining) is int and 0 <= remaining < len(prefilled)):
        category = 'check.prefilled_not_preserved'
        result.append(dict(category=category, source=CLASS_SOURCES[category],
                           evidence={'prefilled_remaining': remaining,
                                     'prefilled_cookie_ids': list(prefilled),
                                     'initial_source': 'episode.randomization.scenario.prefilled_cookie_ids'}))
    return result
