"""历史 2×5 档案只允许空手接管；不裁剪计划，不更改物理状态。"""

from numbers import Integral

import numpy as np

from .archive import ArchiveError


def _check(ok, reason):
    if not ok:
        raise ArchiveError(f'拒绝接管：{reason}')


def _integers(values, label):
    _check(isinstance(values, (tuple, list, np.ndarray)) and
           all(isinstance(v, Integral) and not isinstance(v, bool) for v in values),
           f'{label} 缺失或不是整数序列')
    return list(map(int, values))


def physical_inventory(env):
    # 裁判可能忽略倾倒、未稳定或未释放的饼干；另查盒内几何区域。
    objects = range(len(env._cookie_bodies))
    mask = tuple(bool(env.privileged_cookie_in_target(i)) for i in objects)
    delivered = [i for i in objects if mask[i]]
    region = [i for i in objects if env.privileged_cookie_in_target_region(i)]
    columns = _integers(env.target_column_counts(mask), '物理列计数')
    contacts = [i for i in objects if any(env.privileged_left_finger_contacts(i))
                or any(env.privileged_right_finger_contacts(i))]
    return dict(delivered=delivered, physical_ids=region, columns=columns, contacts=contacts)


def prepare(archive, step, course, factory):
    env, info = course.env, course.info
    _check(step > 0 and not course.ended and not info.get('safety_reason') and
           not info.get('success') and not getattr(env, '_safety_stop', False), '无有效的动作前状态')
    after = archive.row(step - 1)['after']
    _check(env.task_config.required_cookies == info.get('required_cookies') == 10 and
           getattr(env, '_spare_body', None) is None, '只支持单盒 2×5')
    state = physical_inventory(env)
    done, columns = state['delivered'], state['columns']
    n = len(done)
    _check(done == state['physical_ids'], f'物理盒内与已交付 ID 不一致：{state}')
    _check(not state['contacts'], f'夹指接触或持物，无法空手初始化：{state}')
    _check(n < 10 and len(columns) == 2 and sum(columns) == n and
           all(0 <= c <= 5 for c in columns), f'满盒或列计数异常：{state}')
    objects = range(len(env._cookie_bodies))
    mask = tuple(i in done for i in objects)
    slots = _integers(env._target_slot_occupancy(mask), '物理槽位')
    occupied = [j for j, i in enumerate(slots) if i != -1]
    _check(len(slots) == 10 and sorted(slots[j] for j in occupied) == done,
           f'槽位与物理对象不一一对应：slots={slots}, {state}')
    layout = np.asarray(env.TARGET_SLOTS_LOCAL, float)
    _check(layout.shape == (10, 2) and np.isfinite(layout).all(), '目标槽位布局异常')
    centers, col = np.unique(layout[:, 0], return_inverse=True)
    _check(len(centers) == 2 and np.bincount(col).tolist() == [5, 5] and
           np.bincount(col[occupied], minlength=2).tolist() == columns, '槽位分列不符')
    for j in occupied:
        i = slots[j]
        x = env.privileged_cookie_target_position(i)[0]
        _check(env.privileged_cookie_in_slot(i, j) and np.argmin(abs(centers - x)) == col[j],
               f'对象 {i} 与槽位 {j} 不符')
    for name, row in [('档案', after), ('重放', info)]:
        _check(_integers([row.get('cookies_in_target')], name + '数量') == [n],
               f'{name}数量与物理盒不符：{state}')
        flags = row.get('cookies_in_target_mask')
        _check(isinstance(flags, (list, tuple, np.ndarray)) and
               all(isinstance(v, (bool, np.bool_)) for v in flags) and tuple(flags) == mask,
               f'{name}已交付对象不符')
        _check(_integers(row.get('target_slot_occupancy'), name + '槽位') == slots,
               f'{name}槽位或对象 ID 不符')
        # 旧 diagnostics 不保存列计数；上面已根据档案逐槽 ID 重建并核对两列。
        if row is info or 'target_column_counts' in row:
            _check(_integers(row.get('target_column_counts'), name + '列') == columns,
                   f'{name}列计数不符')
    initial = np.asarray(course.contract['layout']['cookie_positions'], float)
    current = np.asarray(env.cookie_positions, float)
    _check(initial.shape == current.shape == (len(mask), 3) and np.isfinite(initial).all()
           and np.isfinite(current).all(), '对象位置证据无效')
    _check(not np.any((current[:, 2] - initial[:, 2] > .04) & ~np.asarray(mask)),
           '存在未交付的高位对象，不能确认空手')
    source = [i for i in objects if env.privileged_cookie_in_source(i)]
    _check(not set(source).intersection(done) and len(source) >= 10 - n, '源盒对象不足或与已交付重叠')
    metadata = getattr(env, 'scenario_metadata', {}) or {}
    _check(set(metadata.get('prefilled_slot_ids', ())).issubset(occupied), '原预填槽位已失效')
    # 只在控制器初始化期间提供预填视图，不覆盖原场景的计分元数据。
    had_metadata = hasattr(env, 'scenario_metadata')
    original = getattr(env, 'scenario_metadata', None)
    try:
        env.scenario_metadata = dict(metadata, prefilled_slot_ids=occupied.copy())
        expert = factory(env)
        expert.reset()
    finally:
        if had_metadata:
            env.scenario_metadata = original
        else:
            del env.scenario_metadata
    _check(not expert.batch_indices and expert.batch_index == 0 and
           (not expert.completed_cookie_indices or sorted(expert.completed_cookie_indices) == done),
           '专家持物、进度或已交付对象冲突')
    expert.completed_cookie_indices = done.copy()
    _check(expert.completed_cookie_indices == done, '专家未继承已交付对象')
    # 计划必须逐列精确覆盖空槽，不能靠截断一个错误计划来通过。
    expected = [(env._target_bin_body, c, tuple(j for j in range(10) if col[j] == c and slots[j] == -1))
                for c in range(2) if columns[c] < 5]
    _check(expert._course_plan == expected and expert.num_batches == len(expected),
           f'剩余计划不匹配：expected={expected}, actual={expert._course_plan}')
    state.update(occupied=occupied, slots=slots, held=[], needed=10 - n,
                 planned_slots=[list(item[2]) for item in expected])
    return expert, state
