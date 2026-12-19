"""从动作前物理帧重算各批交付；复核时不运行策略、不修改目录。"""

import json
from pathlib import Path

import numpy as np

from .resume import CAPACITY, PROFILES, columns_for, ids, require, validate_ids


PROBE_KEYS = (
    "qpos qvel ctrl act warmstart time last_action state eef cookie_pos cookie_quat "
    "box_pos box_quat source_pos source_quat in_box columns finger contact box_contact "
    "grip_box safety hold"
).split()


def first(mask, start):
    indices = ids(mask)
    return start + indices[0] if indices else None


def rounds(action, pos, contact, inside, columns, box, success=False):
    # 动作 t 的结果在状态 t+1；终止帧也参与复核。
    pairs, close = [], None
    for t, opening in enumerate(action[:, 7]):
        if close is None and opening <= 0.36:
            close = t
        elif close is not None and opening >= 0.37:
            pairs.append((close, t))
            close = None
    if close is not None:
        pairs.append((close, None))
    result, start = [], 0
    n = len(action)
    for j, (c, r) in enumerate(pairs):
        stop = pairs[j + 1][0] if j + 1 < len(pairs) else n
        end = stop if r is None else min(stop, r + 21)
        pre, post = inside[c], inside[end]
        high = pos[c : end + 1, :, 2] - pos[0, :, 2] > 0.04
        high[:, pre] = False
        held, lift = [], None
        # 连续八帧抬升，至少四帧有夹指接触；中间物体不必直接碰指。
        if len(high) >= 8:
            window = np.lib.stride_tricks.sliding_window_view
            run = window(high, 8, axis=0).all(-1)
            active = (high & contact[c : end + 1]).any(1)
            run &= (window(active, 8).sum(1) >= 4)[:, None]
            held, lift = ids(run.any(0)), first(run.any(1), c)
        touch = first(contact[start : end + 1, ~pre].any(1), start)
        new, lost = ids(post & ~pre), ids(pre & ~post)
        stable = r is not None and (
            (end - r >= 5 and np.all(inside[end - 4 : end + 1] == post)) or (success and end == n)
        )
        hit = transport = None
        if held:
            hit = first(box[c : end + 1, held].any(1), c)
            xy = pos[c : end + 1, held, :2]
            transport = first(np.linalg.norm(xy - xy[0], axis=2).min(1) > 0.06, c)
        result.append(
            dict(
                c=c,
                r=r,
                touch=touch,
                lift=lift,
                transport=transport,
                hit=hit,
                held=held,
                base=ids(pre),
                new=new,
                lost=lost,
                cols=columns[end].tolist(),
                jump=int(inside[r + 1].sum()) - int(inside[r].sum()) if r is not None else None,
                end=end,
                stable=bool(stable),
                before_ok=bool(c >= 4 and np.all(inside[c - 4 : c + 1] == pre)),
                net=int(post.sum()) - int(pre.sum()),
                ok=bool(stable and not lost and len(new) == 5 and new == held and transport is not None),
            )
        )
        start = r + 1 if r is not None else n
    return result


def physical_rounds(d, success):
    return rounds(
        d["last_action"][1:],
        d["cookie_pos"],
        d["contact"],
        d["in_box"],
        d["columns"],
        d["box_contact"],
        success,
    )


def check_point(d, t, done, held):
    require(type(t) is int and 0 <= t < len(d["in_box"]), "步号越界")
    mask = d["in_box"][t]
    validate_ids(done, held, mask)
    require(not d["safety"][: t + 1].any() and not d["grip_box"][t], "安全停止或夹指碰盒")
    require(
        any(
            d["columns"][t].tolist() == columns_for(len(done), cap)
            for cap in CAPACITY.values()
            if len(done) < 2 * cap
        ),
        "错列或溢列",
    )
    fingers = d["finger"][t]
    contact = d["contact"][t]
    require(
        np.array_equal(fingers.any(0), contact) and set(ids(contact)) <= set(held), "夹指接触批外对象"
    )
    height = d["cookie_pos"][t, :, 2] - d["cookie_pos"][0, :, 2]
    require(ids((height > 0.04) & ~mask) == sorted(held), "高位对象不符")
    if held:
        require(0 <= d["last_action"][t, 7] <= 0.36 and fingers[:, held].any(1).all(), "未双指闭合")
        require(not d["box_contact"][t, held].any(), "持物碰盒")
        xyz = d["cookie_pos"][t, held]
        require(np.linalg.norm(xyz - xyz.mean(0), axis=1).max() < 0.04, "持物分散")


def check_batches(d, r):
    cap = CAPACITY[r["task"]]
    batches = physical_rounds(d, r["success"])
    require(len(batches) == 2 * cap // 5 and batches == r["rounds"], "实测批次与回执不符")
    events, done = [], []
    cut = r["cut"]
    check_point(d, cut, r["done"], r["held"])
    past = len(r["done"]) // 5
    require(past < len(batches) and len(r["reports"]) == len(batches) - past, "专家批次不符")
    for j, x in enumerate(batches):
        c, t, u, b, end = (x[key] for key in ("c", "lift", "transport", "hit", "end"))
        h = x["held"]
        require(
            x["ok"]
            and x["before_ok"]
            and x["base"] == sorted(done)
            and b is not None
            and c < t <= u < b <= end,
            "非完整五块搬运",
        )
        if j < past:
            require(end <= cut and h == sorted(r["done"][5 * j : 5 * j + 5]), "历史批次错混")
        else:
            require(sorted(r["reports"][j - past]["cookies"]) == h, "专家报告与实搬不符")
            if j == past and r["held"]:
                require(h == sorted(r["held"]) and t <= cut < b, "持五交接不符")
                # 接手后不能先松开再重抓；进入实际释放阶段前保持双指和原开度。
                opening = next((i for i, phase in r['phases'] if phase == 'OPEN'), None)
                require(opening is not None and opening > cut, '缺少真实持物释放阶段')
                stop = min(opening, b)
                require(d['finger'][cut:stop,:,h].any(-1).all() and
                        np.ptp(d['last_action'][cut:stop+1,7]) < 1e-6, '接手后夹持中断')
            else:
                require(c >= cut, "接管前已闭合")
        pos = d["cookie_pos"][:, h]
        span = np.linalg.norm(pos[t:b] - pos[t:b].mean(1, keepdims=True), axis=-1).max()
        dual = d["finger"][t : u + 1, :, h].any(-1).all(1)
        require(
            dual.mean() > 0.8 and span < 0.04 and (pos[t : u + 1, :, 2] - pos[0, :, 2] > 0.035).all(),
            "未持续夹持五块运输",
        )
        free = first(~d["contact"][b : end + 1, h].any(1), b)
        require(free is not None and not d["contact"][end, h].any(), "未完全松开")
        done.extend(h)
        # 已稳定交付的对象必须一直在盒内，包括两次闭合之间的空档。
        require(d["in_box"][end:, h].all() and x["cols"] == columns_for(len(done), cap), "掉落或溢列")
        events.append(
            dict(
                ids=h,
                transport=u,
                hit=b,
                free=free,
                end=end,
                dual_ratio=float(dual.mean()),
                max_radius_m=float(span),
                hold=int(d["hold"][end]),
            )
        )
    return events


def frame_error(parent, camera, cut, image):
    original = np.load(parent / (camera + ".npy"), mmap_mode="r")
    require(
        image.shape == original[cut].shape == (256, 256, 3)
        and image.dtype == original.dtype == np.uint8,
        "相机格式不符",
    )
    mae = float(np.abs(image.astype(float) - original[cut]).mean())
    require(mae < 1 and image.std() > 1, "相机首帧错位或空白")
    return mae


def _audit(parent, out):
    from .capture import CAMS

    meta = json.loads((parent / "meta.json").read_text(encoding="utf-8"))
    r = json.loads((out / "receipt.json").read_text(encoding="utf-8"))
    cut, n = r["cut"], r["steps"]
    length = n - cut
    require(
        all(r[k] == meta[k] for k in ("task", "seed", "model"))
        and r.get("profile", "basic") == meta["profile"] in PROFILES,
        "父轨迹身份不符",
    )
    require(
        r["replay"] is True
        and r["takeover"] is True
        and r["init_error"] == 0
        and r.get("force_at", cut + 1) == cut + 1
        and r["protected"] is False,
        "接管记录不符",
    )
    require(
        r["success"] is True
        and r["cookies_in_target"] == 2 * CAPACITY[r["task"]]
        and r["safety"] is False
        and not r["safety_reason"]
        and not r["failure_reason"],
        "官方结果未通过",
    )
    require(
        r["export"] is True
        and r["chain_ok"] is True
        and length == r["L"] >= 50
        and r["starts"] == length - 49
        and 0 <= cut < meta["steps"],
        "导出区间不符",
    )
    with np.load(out / "physics.npz") as files:
        d = {k: files[k] for k in PROBE_KEYS}
    require(all(len(v) == n + 1 and np.isfinite(v).all() for v in d.values()), "物理帧缺失或非有限值")
    a = d["last_action"][1:]
    require(a.shape == (n, 16) and d["state"].shape == (n + 1, 16), "实际动作或本体不是16维")
    require(
        not d["safety"].any()
        and d["hold"][-1] >= 5
        and np.array_equal(d["finger"].any(1), d["contact"]),
        "安全、成功保持或夹指记录异常",
    )
    with np.load(parent / "steps.npz") as data:
        require(
            np.array_equal(a[:cut], data["action"][:cut])
            and r["chunk_start"] == data["chunk_start"][cut],
            "前缀动作或预测块不符",
        )
        for k in PROBE_KEYS:
            source = data[k][: cut + 1]
            require(
                source.shape == d[k][: cut + 1].shape
                and np.allclose(source, d[k][: cut + 1], atol=1e-7, rtol=0),
                "动作前物理回放不符：" + k,
            )
    require(
        np.abs(np.diff(d["last_action"][cut:, :7], axis=0)).max() <= 0.050001
        and np.abs(a[cut:, 8:] - d["last_action"][cut, 8:]).max() < 1e-6
        and r["right_drift"] < 1e-6,
        "关节跳变或右臂漂移",
    )
    for key, expected in [("state", d["state"][cut:-1]), ("action", a[cut:])]:
        require(np.array_equal(np.load(out / (key + ".npy")), expected), "非专家后缀：" + key)
    mae = {}
    for camera in CAMS:
        images = np.load(out / (camera + ".npy"), mmap_mode="r")
        require(len(images) == length and images[-1].std() > 1, "图像缺失或空白")
        mae[camera] = frame_error(parent, camera, cut, images[0])
        require(abs(mae[camera] - r["frame_mae"][camera]) < 1e-7, "首帧误差与回执不符")
    events = check_batches(d, r)
    phases = r["phases"]
    require(
        phases[0] == [cut, "MOVE_TO_SLOT" if r["held"] else "SELECT_COOKIE"]
        and all(cut <= i < n for i, _ in phases)
        and all(x[0] < y[0] for x, y in zip(phases, phases[1:])),
        "专家阶段错位",
    )
    boundaries = [i for i, s in phases if s == "SELECT_COOKIE" and i > cut]
    pending = events[len(r["done"]) // 5 :]
    require(
        len(boundaries) == len(pending) - 1
        and all(x["end"] <= i < y["transport"] for i, x, y in zip(boundaries, pending, pending[1:])),
        "恢复边界错位",
    )
    boundary = boundaries[0] if boundaries else n
    return dict(
        ok=True,
        errors=[],
        checked=True,
        branch=out.name,
        events=events,
        recovery_end_step=boundary,
        recovery=[cut, boundary],
        ordinary=[boundary, n],
        export=True,
        frame_mae=mae,
    )


def audit(parent: Path, out: Path) -> dict:
    try:
        return _audit(Path(parent), Path(out))
    except Exception as exc:
        return dict(
            ok=False,
            checked=False,
            export=False,
            recovery_end_step=None,
            errors=[f"{type(exc).__name__}: {exc}"],
        )
