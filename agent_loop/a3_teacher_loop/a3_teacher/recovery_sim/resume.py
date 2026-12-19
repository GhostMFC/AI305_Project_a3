"""只重建官方专家的进度和握持偏移，不写入仿真状态。"""

import numpy as np


CAPACITY = {"2x5": 5, "2x10": 10}
PROFILES = ("basic", "medium", "advanced")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def ids(mask):
    return np.flatnonzero(mask).tolist()


def columns_for(count, capacity):
    return [min(count, capacity), max(0, count - capacity)]


def validate_ids(done, held, mask):
    require(len(done) in (0, 5, 10, 15) and len(held) in (0, 5), "不是整批五块")
    group = [*done, *held]
    require(all(type(i) is int and 0 <= i < len(mask) for i in group), "对象编号越界")
    require(len(set(group)) == len(group) and sorted(done) == ids(mask), "对象重复、错混或入盒不符")


def physical(e):
    d = e.data
    return np.concatenate(
        [
            np.ravel(a)
            for a in (
                d.qpos,
                d.qvel,
                d.ctrl,
                d.act,
                d.mocap_pos,
                d.mocap_quat,
                e.last_applied_action,
                d.qacc_warmstart,
                d.time,
            )
        ]
    )


def resume(e, task, seed, done, held, rec):
    from a3_dual_arm_sim.controllers.course_expert import (
        A3Course2x10Expert,
        A3Course2x5Expert,
        CookiePhase,
    )
    from a3_dual_arm_sim.controllers.placement_order import ordered_column

    before = physical(e)
    capacity = CAPACITY[task]
    big = capacity == 10
    k = len(done) // 5
    mask = tuple(e.privileged_cookie_in_target(i) for i in range(len(e._cookie_bodies)))
    validate_ids(done, held, mask)
    require(len(done) < 2 * capacity, "任务已满")
    cols = e.target_column_counts(mask)
    rec["columns"] = list(cols)
    require(
        [cols[ordered_column(e, i)] for i in range(2)] == columns_for(len(done), capacity),
        "已交付列顺序不符或溢列",
    )
    centers = np.unique(np.asarray(e.TARGET_SLOTS_LOCAL)[:, 0])
    for j in range(k):
        points = np.array([e.privileged_cookie_target_position(i) for i in done[5 * j : 5 * j + 5]])
        col = ordered_column(e, 5 * j // capacity)
        require(np.all(np.argmin(abs(points[:, 0, None] - centers), 1) == col), "不同批次混列")
        # 半列的五块必须在负 y 端，给下一批留出空间。
        if big and k % 2 and j == k - 1:
            require(points[:, 1].max() < 0, "半列占用下一批空间")

    x = A3Course2x10Expert(e, first_grasp=5, sampling_seed=seed) if big else A3Course2x5Expert(e)
    if big:
        # 右列高位达到关节边界时，用小幅俯仰给腕部留出可达空间。
        original_pose = x._place_pose
        def reachable_pose(clearance=0.0, column_index=None):
            pos, rot = original_pose(clearance, column_index)
            if (x.phase is CookiePhase.MOVE_TO_SLOT and x.batch_index == 2 and
                    column_index is None and clearance > 0 and x.phase_steps >= 90):
                if (np.linalg.norm(e.data.qvel[:7]) < .01 and
                        abs(e.last_applied_action[1]) > 1.55):
                    rec.setdefault('transit_adjustment', dict(batch=3, phase_step=x.phase_steps,
                                                              pitch_deg=-6,local_delta_m=[-.002,0,.001]))
            if column_index is None and x.batch_index == 2 and 'transit_adjustment' in rec:
                box = x.data.xmat[x._tb_id].reshape(3,3)
                c,s = np.cos(np.deg2rad(-6)),np.sin(np.deg2rad(-6))
                pitch = np.array([[c,0,s],[0,1,0],[-s,0,c]])
                center = pos + rot @ x._group_offset
                rot = box @ pitch @ box.T @ rot
                pos = center + box @ np.array([-.002,0,.001]) - rot @ x._group_offset
            return pos,rot
        x._place_pose = reachable_pose
    x.completed_cookie_indices = list(done)
    x.batch_index = k
    contacts = {i for i in range(len(mask)) if any(e.privileged_left_finger_contacts(i))}
    require(contacts <= set(held), "夹指接触批外对象")
    if held:
        src = np.asarray(e.SOURCE_POSITIONS)
        require(np.ptp(src[held, 0]) < 1e-6, "持物跨源列")
        x.batch_indices = sorted(held, key=lambda i: src[i, 1])
        x.current_cookie_index = x.batch_indices[0]
        x.target_slot_index = k
        x.selected_source_column_index = int(np.argmin(abs(np.unique(src[:, 0]) - src[held[0], 0])))
        chain, forces = x._contact_chain()
        rec["forces"] = forces.tolist()
        require(chain, "未形成五块双指受力链")
        x._opening = float(e.last_applied_action[7])
        require(0 <= x._opening <= 0.36, "持物开度异常")
        rotation = e.data.site_xmat[x._l_site].reshape(3, 3)
        x._held_offsets = (x._positions() - e.data.site_xpos[x._l_site]) @ rotation
        x._group_offset = x._held_offsets.mean(0)
        x.release_opening = 0.49
        if big:
            x._set_release_opening()
        x.batch_reports.append(dict(cookies=x.batch_indices, released=False, origin="student_lift"))
        x._advance(CookiePhase.MOVE_TO_SLOT)
        x._place_pose(0.06)
        rec.update(offset=x._group_offset.tolist(), opening=x._opening, release=x.release_opening)
    rec["init_error"] = float(abs(physical(e) - before).max())
    require(rec["init_error"] == 0, "接管改变了物理状态")
    return x
