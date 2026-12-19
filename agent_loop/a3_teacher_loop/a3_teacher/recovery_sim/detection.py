"""从 capture 的动作前物理记录定位异常轮；不访问图像、模型或仿真器。"""

from __future__ import annotations

import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as windows


def _ids(mask):
    return np.flatnonzero(mask).tolist()


def _first(mask, start=0):
    hits = np.flatnonzero(mask)
    return int(hits[0]) + start if hits.size else None


def _load(parent, meta):
    # 状态 n 只存在于 after，不能把动作 n-1 前的状态重复一遍。
    n = meta["steps"]
    if meta["task"] not in ("2x5", "2x10") or not n:
        raise ValueError("任务或步数不符")
    with (
        np.load(parent / "steps.npz", allow_pickle=False) as trace,
        np.load(parent / "after.npz", allow_pickle=False) as final,
    ):
        action = trace["action"]
        m = trace["in_box"].shape[1]
        shapes = dict(
            in_box=(m,),
            columns=(2,),
            cookie_pos=(m, 3),
            contact=(m,),
            finger=(2, m),
            box_contact=(m,),
            grip_box=(),
            cookie_quat=(m, 4),
            box_pos=(3,),
            box_quat=(4,),
            safety=(),
            hold=(),
        )
        if action.shape != (n, 16) or not np.isfinite(action).all():
            raise ValueError("缺少实际动作")
        data = {}
        for key, shape in shapes.items():
            a = np.concatenate((trace[key], final[key][None]))
            if a.shape != (n + 1, *shape) or not np.isfinite(a).all():
                raise ValueError("状态尺寸或数值异常：" + key)
            if (
                key in ("in_box", "finger", "contact", "box_contact", "grip_box", "safety")
                and a.dtype != bool
            ):
                raise ValueError("掩码类型不符：" + key)
            data[key] = a
        inside = data["in_box"]
        if not (
            np.array_equal(inside[1:], trace["in_box_after"])
            and np.array_equal(data["contact"], data["finger"].any(1))
            and np.array_equal(data["columns"].sum(1), inside.sum(1))
        ):
            raise ValueError("动作前后、夹指接触或列计数矛盾")
        success = meta["score"]["success"]
        if success != bool(trace["success_after"][-1]) or (
            success and (data["hold"][-1] < 5 or not trace["term"][-1] or data["safety"][-1])
        ):
            raise ValueError("官方终止记录不一致")
    if (parent/'reset.json').is_file():
        data['footprint'] = json.loads((parent/'reset.json').read_text(encoding='utf8')).get('footprint')
    return action[:, 7], data, success


def _groups(grip, data):
    # 滞回区沿用上一状态。短暂张开后继续同一抓取，保留每个原始边沿供复查。
    pairs, c = [], None
    for t, g in enumerate(grip):
        if c is None and g <= 0.36:
            c = t
        elif c is not None and g >= 0.37:
            pairs.append((c, t))
            c = None
    if c is not None:
        pairs.append((c, None))
    groups = []
    for c, r in pairs:
        if groups:
            prev = groups[-1][-1][1]
            if c - prev < 5 and np.all(data["in_box"][prev : c + 1] == data["in_box"][prev]):
                groups[-1].append((c, r))
                continue
        groups.append([(c, r)])
    return groups


def _lift(data, c, stop, pre):
    # 与 rounds.py 相同：同窗持续抬高 8 帧，至少 4 帧有高处夹指接触。
    # 组内中间饼干可以不碰指；不能把不同时间轮流弹起的对象并作一次多抓。
    pos = data["cookie_pos"]
    high = (pos[c : stop + 1, :, 2] - pos[0, :, 2] > 0.04) & ~pre
    if len(high) < 8:
        return [], None, None
    active = (high & data["contact"][c : stop + 1]).any(1)
    run = windows(high, 8, axis=0).all(-1) & (windows(active, 8).sum(1) >= 4)[:, None]
    k = int(run.sum(1).argmax())
    held = _ids(run[k])
    if not held:
        return [], None, None
    lift = c + k
    xy = pos[lift : stop + 1, held, :2]
    trans = _first((np.linalg.norm(xy - pos[c, held, :2], axis=2) > 0.06).all(1), lift)
    return held, lift, trans


def _round(data, pulses, start, stop, official, cap):
    c, r = pulses[0][0], pulses[-1][1]
    end = min(stop, r + 21) if r is not None else stop
    inside, cols = data["in_box"], data["columns"]
    pre, post = inside[c], inside[end]
    held, lift, trans = _lift(data, c, r if r is not None else end, pre)
    hit = _first(data["box_contact"][c : end + 1, held].any(1), c)
    touch = _first(data["contact"][start : end + 1, ~pre].any(1), start)
    full = r is not None and end == r + 21
    early = bool(official and end == len(inside) - 1 and not full and np.all(cols[end] == cap))
    stable = early or bool(
        full
        and np.all(inside[end - 4 : end + 1] == post)
        and np.all(cols[end - 4 : end + 1] == cols[end])
    )
    before = bool(
        c >= 4 and np.all(inside[c - 4 : c + 1] == pre) and np.all(cols[c - 4 : c + 1] == cols[c])
    )
    ratio = None
    if lift is not None:
        fingers = data["finger"][lift : (trans or r or end) + 1, :, held]
        ratio = float(fingers.any(-1).all(1).mean())
    return dict(
        c=c,
        r=r,
        pulses=pulses,
        end=end,
        touch=touch,
        lift=lift,
        transport=trans,
        hit=hit,
        held=held,
        base=_ids(pre),
        new=_ids(post & ~pre),
        lost=_ids(pre & ~post),
        cols=cols[end].tolist(),
        net=int(post.sum()) - int(pre.sum()),
        before_ok=before,
        jump=None if r is None else int(inside[r + 1].sum()) - int(inside[r].sum()),
        dual_ratio=ratio,
        stable=stable,
        early_success=early,
        ok=False,
    )


def _damage(data, start, stop, protected, release):
    # 单纯触盒是正常放置；只有安全停、持续倾倒或旧物出盒才报损害。
    s = slice(start, stop + 1)
    events = []
    safety = _first(data["safety"][s], start)
    if safety is not None:
        collision = data["grip_box"][max(start, safety - 2) : safety + 1].any()
        events.append((safety, "collision" if collision else "safety_stop", "unknown"))
    if stop - start >= 4:
        q = data["cookie_quat"][s]
        down = abs(1 - 2 * (q[..., 1] ** 2 + q[..., 2] ** 2)) < 0.5
        tipped = _first(windows(down, 5, axis=0).all(-1).any(1), start)
        if tipped is not None:
            events.append((tipped, "toppled", "unknown"))
    lost = _first(~data["in_box"][s, protected].all(1), start)
    if lost is not None:
        contact = data["contact"][max(start, lost - 4) : lost + 1, protected].any()
        retreat = release is not None and lost > release and contact
        events.append(
            (lost, "retreat_knock" if retreat else "old_loss", "retreat" if retreat else "unknown")
        )
    return min(events) if events else None


def _drop(data, row):
    # 释放或托底前离组下落才算滑落；整体正常下降不算。
    t, held, trans = row["lift"], row["held"], row["transport"]
    stop = min(x for x in (row["r"], row["hit"], row["end"]) if x is not None)
    if t is None or stop - t < 3:
        return None
    z = data["cookie_pos"][t:stop, held, 2]
    free = ~data["contact"][t:stop, held].any(1)
    fall = (z.max(1, keepdims=True) - z > 0.035) | (
        free[:, None] & (np.maximum.accumulate(z, axis=0) - z > 0.04)
    )
    step = _first(windows(fall, 3, axis=0).all(-1).any(1), t)
    if step is not None:
        phase = "transport" if trans is not None and step >= trans else "lift"
        return step, phase + "_slip", phase


def _classify(data, row, start, stop, cap):
    c, r, end, held = (row[k] for k in ("c", "r", "end", "held"))
    evidence = _damage(data, start, stop, row["base"], r)
    events = [evidence] if evidence else []
    if held and len(held) != 5:
        events.append((row["lift"], "over_grasp" if len(held) > 5 else "under_grasp", "pick"))
    drop = _drop(data, row)
    if drop:
        events.append(drop)
    if r is None and not row["early_success"]:
        if end - c >= 500:
            events.append((c + 500, "no_release", "unknown"))
    elif not held:
        if r is not None and r - c >= 8 and row["stable"] and not row["new"]:
            events.append((r, "empty_grasp", "pick"))
    elif row["stable"] and row["new"] != held:
        if set(row["new"]) - set(held):
            events.append((end, "id_mismatch", "unknown"))
        elif r is not None:
            inside = data["in_box"][r : end + 1, held]
            entered = _first(windows(inside.all(1), 5).all(1), r) if len(inside) >= 5 else None
            if entered is not None:
                loss = _damage(data, entered + 4, end, held, r)
                if loss:
                    events.append(loss)
            else:
                # 使用盒局部坐标；只在明确越界或高处无支撑时细分放置失败。
                delta = data["cookie_pos"][r, held] - data["box_pos"][r]
                q = data["box_quat"][r]
                v = -q[1:]
                local = delta + 2 * np.cross(v, np.cross(v, delta) + q[0] * delta)
                outside = (abs(local[:, :2]) > [0.063, 0.035 if cap == 5 else 0.050834]).any()
                geometry = data.get('footprint')
                if geometry:
                    # 沿用官方旋转后包围盒判定，不能只看中心是否落在盒内。
                    from scipy.spatial.transform import Rotation
                    target = Rotation.from_quat(np.roll(q, -1)).as_matrix()
                    cookies = Rotation.from_quat(np.roll(data['cookie_quat'][r,held],-1,axis=1)).as_matrix()
                    extent = np.abs(target.T @ cookies) @ np.asarray(geometry['half'])
                    margin = np.asarray(geometry['inner']) - abs(local[:,:2]) - extent[:,:2]
                    row['wall_margin_m'] = margin.min(0).tolist()
                    outside = bool((margin < -geometry['tolerance']).any())
                high = local[:, 2].min() > 0.08 and row["hit"] is None
                kind = "early_release" if high else "misaligned" if outside else "incomplete_delivery"
                events.append((r if high or outside else end, kind, "place"))
    if r is not None and end == r + 21 and not row["stable"]:
        events.append((end, "unstable", "place"))
    if row["stable"] and row["new"] == held and len(held) == 5:
        total = len(row["base"]) + 5
        if row["cols"] != [min(cap, total), max(0, total - cap)]:
            events.append((end, "wrong_column", "place"))
        # 窗后至下一次闭合也要保护新交付物，不能把撤离损坏带到下一轮基线。
        loss = _damage(data, end, stop, held, r)
        if loss:
            events.append(loss)
    if events:
        return min(events)
    row["ok"] = bool(
        row["before_ok"]
        and row["stable"]
        and len(held) == 5
        and row["new"] == held
        and row["transport"] is not None
        and row["hit"] is not None
        and row["lift"] <= row["transport"] < row["hit"]
        and row["dual_ratio"] > 0.8
        and not data["contact"][end, held].any()
    )
    return None


def detect(parent: Path) -> dict:
    """只返回首个有物理证据的异常轮；证据断裂时不跳到后面的失败轮。"""
    result = dict(status="unknown", rounds=[], done=[], first=None, reason="缺少完整搬运证据")
    try:
        meta = json.loads((parent / "meta.json").read_text(encoding="utf-8"))
        result.update({k: meta[k] for k in ("task", "seed", "steps")})
        grip, data, success = _load(parent, meta)
    except (ValueError, TypeError, KeyError, IndexError, OSError, EOFError, BadZipFile) as exc:
        result["reason"] = str(exc)
        return result
    cap = 5 if meta["task"] == "2x5" else 10
    n, start = len(grip), 0
    groups = _groups(grip, data)
    for i, pulses in enumerate(groups):
        stop = groups[i + 1][0][0] if i + 1 < len(groups) else n
        row = _round(data, pulses, start, stop, success, cap)
        event = _classify(data, row, start, stop, cap)
        if (
            event is None
            and row["r"] is not None
            and row["r"] - row["c"] < 8
            and not row["held"]
            and not row["new"]
        ):
            result.setdefault("ignored_pulses", []).extend(pulses)
            continue
        result["rounds"].append(row)
        if event:
            row["step"], row["kind"], row["phase"] = event
            result.update(status="anomaly", first=row, reason=row["kind"])
            return result
        if not row["ok"] or row["base"] != result["done"]:
            return result
        result["done"] = sorted(row["base"] + row["new"])
        start = row["end"]
    if success and len(result["done"]) == 2 * cap:
        result.update(status="success", reason="官方成功且各轮物理证据齐全")
    elif n - start >= 600:
        # 没有真实闭合，不能把超时步伪造成抓取点。
        result.update(status="anomaly", reason="stall")
        row = dict(
            c=None,
            r=None,
            held=[],
            touch=None,
            lift=None,
            hit=None,
            end=n,
            kind="stall",
            step=start + 600,
            phase="unknown",
            ok=False,
            base=result["done"],
        )
        result["rounds"].append(row)
        result["first"] = row
    return result
