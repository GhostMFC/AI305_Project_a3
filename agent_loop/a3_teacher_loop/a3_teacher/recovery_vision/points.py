"""动作前点位：视觉决定归因，物理筛查决定能否复现。"""

from __future__ import annotations


def require(value, reason):
    if not value:
        raise ValueError(reason)


def candidates(parent, anomaly):
    from ..recovery_sim import screen_many

    first = anomaly["first"]
    done = anomaly["done"]
    close = first["c"]
    touch = first.get("touch")
    end = min(close, touch if touch is not None else close)
    previous = anomaly["rounds"].index(first) - 1
    begin = max(2, anomaly["rounds"][previous]["end"] if previous >= 0 else 2)
    safe = {}

    def add(start, stop, held):
        if start >= stop:
            return
        checks = screen_many(parent, list(range(start, stop)), done, held)
        for step, check in checks.items():
            if check["ok"] is True and start <= step < stop:
                safe[step] = dict(done=done, held=held, screen=check)

    add(begin, end, [])
    if len(first["held"]) == 5 and first.get("lift") is not None:
        stop = min(t for t in (first.get("hit"), first.get("r"), first["end"]) if t is not None)
        add(first["lift"], stop, first["held"])
    return safe


def select(safe, diagnosis, blocks, starts):
    error = diagnosis["error_interval"][0]
    key = int(starts[error])
    phase = diagnosis["failure_phase"]
    target = diagnosis["near_step"]
    eligible = sorted(k for k in safe if k <= min(error, diagnosis["first_visible_step"]))
    require(len(eligible) >= 2, "缺少两个已确认的安全动作前点")
    priority = phase in ("place", "retreat", "transport")
    # 近点首先保证可恢复的阶段，再取离视觉建议最近的安全点。
    near = min(eligible[1:], key=lambda k: (bool(safe[k]["held"]) != priority, abs(k - target), -k))
    earlier = [k for k in eligible if k < near]
    # 远点覆盖产生首错动作的预测时刻；起始块不可用则退到阶段中段。
    full = [k for k in earlier if k <= min(key, near - 50)]
    cover = [k for k in earlier if k <= key]
    if full:
        far, why = max(full), "covers_error_chunk_and_50"
    elif cover:
        far, why = min(cover, key=lambda k: abs(k - (earlier[0] + near) // 2)), "covers_error_chunk"
    else:
        far, why = (
            min(
                earlier,
                key=lambda k: abs(
                    k - min(near - 50 if near - 50 >= earlier[0] else near, (earlier[0] + near) // 2)
                ),
            ),
            "phase_midpoint",
        )

    def point(side, step, reason):
        return dict(
            side=side,
            step=step,
            **safe[step],
            chunk=int(blocks[step]),
            chunk_start=int(starts[step]),
            reason=reason,
            covers_error_chunk=step <= key,
        )

    return dict(
        near=point("near", near, diagnosis["near_reason"]),
        far=point("far", far, why),
        first_error_step=error,
        error_chunk=int(blocks[error]),
        error_chunk_start=key,
        failure_phase=phase,
        diagnosis=diagnosis,
    )
