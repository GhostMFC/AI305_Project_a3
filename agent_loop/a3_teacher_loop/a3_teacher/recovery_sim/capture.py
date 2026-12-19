"""继承 231241 的动作前无损采集格式；学生只收官方观测。"""

import json
import numpy as np
from ..contract import now_text as now
from ..recovery_pool import ident, write


def bench(task, profile):
    from a3_dual_arm_sim.workflows.benchmark_cookie_batch_cli import (
        make_cookie_benchmark,
        load_randomization_config,
        load_cookie_2x10_settings,
    )

    cfg, first = (
        load_cookie_2x10_settings(None) if task == "2x10" else (load_randomization_config(None), None)
    )
    cfg["profile"] = profile
    return make_cookie_benchmark(
        task=task,
        protocol="course-v1",
        profile=profile,
        first_grasp=first,
        source_column=cfg["source_column"],
        randomization_settings=cfg,
        max_steps=12000 if task == "2x10" else 6000,
        render=False,
    )


CAMS = ("front", "left_wrist", "right_wrist")


def log(v):
    print(now(), v, flush=True)


def probe(e, obs):
    m, d = e.model, e.data
    ids = list(e._cookie_bodies)
    cookie = {int(i): k for k, i in enumerate(ids)}
    n = len(ids)
    finger = np.zeros((2, n), bool)
    box = np.zeros(n, bool)
    pairs = []
    gripbox = False
    for a, b in d.contact.geom:
        x, y = (int(m.geom_bodyid[i]) for i in (a, b))
        g, h = m.geom(int(a)).name, m.geom(int(b)).name
        if g.startswith(("L_", "target_bin")) or h.startswith(("L_", "target_bin")):
            pairs.append([int(a), int(b)])
            for z, u in ((g, y), (h, x)):
                if z.startswith("L_finger_"):
                    if u in cookie:
                        finger[int("outer" in z), cookie[u]] = True
                    if u == e._target_bin_body:
                        gripbox = True
                if z.startswith("target_bin") and u in cookie:
                    box[cookie[u]] = True
    inside = tuple(e.privileged_cookie_in_target(i) for i in range(n))
    return dict(
        qpos=d.qpos.copy(),
        qvel=d.qvel.copy(),
        ctrl=d.ctrl.copy(),
        act=d.act.copy(),
        warmstart=d.qacc_warmstart.copy(),
        time=d.time,
        last_action=e.last_applied_action,
        state=obs["observation.state"].copy(),
        eef=obs["observation.eef_pose"].copy(),
        cookie_pos=d.xpos[ids],
        cookie_quat=d.xquat[ids],
        box_pos=d.body("target_bin").xpos.copy(),
        box_quat=d.body("target_bin").xquat.copy(),
        source_pos=d.body("source_bin").xpos.copy(),
        source_quat=d.body("source_bin").xquat.copy(),
        in_box=np.asarray(inside, bool),
        columns=e.target_column_counts(inside),
        finger=finger,
        contact=finger.any(0),
        box_contact=box,
        grip_box=gripbox,
        safety=bool(obs["safety_stop"]),
        hold=e._success_hold_count,
    ), pairs


def _capture(folder, student, spec):
    import torch

    task, seed, profile = spec["task"], spec["seed"], spec["profile"]
    folder.mkdir()
    b = bench(task, profile)
    e = b.create_env(render_cameras=True)
    student.inference_seed = seed
    rows = []
    closed = False
    release = None
    base = set()
    history = []
    reason = None
    last = {}
    start = now()
    images = {}
    current = {}
    chunks = []
    original = e.step
    act = student.act

    def choose(obs, prompt):
        assert prompt == "Fill the target box." and not torch.is_autocast_enabled("cuda")
        t = len(rows)
        current["obs"] = obs
        if not t:
            assert ident(e.randomization_metadata) == ident(spec["reset"])
            write(
                folder / "reset.json",
                dict(
                    metadata=b.last_attempt_metadata,
                    footprint=dict(half=np.asarray(e.COOKIE_HALF_SIZE).tolist(),
                                   inner=np.asarray(e.TARGET_INNER_HALF_SIZE).tolist(),
                                   tolerance=float(e.CONTACT_CONTAINMENT_TOLERANCE_M)),
                    geoms=[e.model.geom(j).name for j in range(e.model.ngeom)],
                ),
            )
            for k in CAMS:
                im = obs["observation.images." + k]
                assert im.shape == (256, 256, 3) and im.dtype == np.uint8, (k, im.shape, im.dtype)
                images[k] = np.lib.format.open_memmap(
                    folder / (k + ".npy"), mode="w+", dtype="uint8", shape=(b.max_steps, 256, 256, 3)
                )
        for k in CAMS:
            images[k][t] = obs["observation.images." + k]
        # 真实队列耗尽时刻才是新预测块的起点。
        pending = len(student._policy._queues["action"])
        if pending == 0:
            chunks.append(t)
        assert chunks[-1] == t // 50 * 50 and pending == (-t) % 50
        cmd = act(obs, prompt)
        assert len(student._policy._queues["action"]) == 49 - t % 50
        return cmd

    def step(cmd):
        nonlocal closed, release, base, reason, last
        t = len(rows)
        r, pairs = probe(e, current["obs"])
        obs, reward, term, trunc, info = original(cmd)
        last = obs
        r.update(
            action=np.array(info["applied_action"]),
            raw=student.last_raw_action[:8].copy(),
            requested=cmd.copy(),
            student_state=r["state"][:8].copy(),
            chunk=len(chunks) - 1,
            chunk_start=chunks[-1],
            success_after=bool(info["success"]),
            safety_after=bool(obs["safety_stop"]),
            term=bool(term),
            trunc=bool(trunc),
            in_box_after=np.array(info["cookies_in_target_mask"], bool),
        )
        rows.append(r)
        ids = set(np.flatnonzero(r["in_box_after"]).tolist())
        grip = r["action"][7]
        history.append(ids)
        event = ""
        if grip <= 0.36 and not closed:
            closed = True
            event = "close"
            base = set(np.flatnonzero(r["in_box"]).tolist())
            release = None
        elif grip >= 0.37 and closed:
            closed = False
            release = t
            event = "release"
        if release is not None and t >= release + 20 and all(x == ids for x in history[-5:]):
            event = "stable"
            release = None
            if not base <= ids or len(ids) - len(base) != 5:
                reason = "stable_nonfive_or_loss"
        if (
            not term
            and not trunc
            and (
                reason
                or (t >= 599 and not any(x["action"][7] <= 0.36 for x in rows[-600:]))
                or (closed and t >= 499 and all(x["action"][7] < 0.37 for x in rows[-500:]))
            )
        ):
            reason = reason or "no_close_600_or_no_release_500"
            student.finished = True
        if event or t % 100 == 0:
            log((task, seed, t, event, sorted(ids), reason))
        print(
            json.dumps(
                dict(
                    t=t,
                    pre_geom_pairs=pairs,
                    transition=event,
                    after_ids=sorted(ids),
                    success=bool(info["success"]),
                    safety=bool(obs["safety_stop"]),
                )
            ),
            file=events,
        )
        return obs, reward, term, trunc, info

    student.act = choose
    student.finished = False
    e.step = step
    try:
        with (folder / "events.jsonl").open("x") as events:
            score = b.run_episode(student, seed, env=e).to_dict()
        after, pairs = probe(e, last)
        np.savez(folder / "after.npz", **after)
        data = {k: np.asarray([r[k] for r in rows]) for k in rows[0]}
        np.savez(folder / "steps.npz", **data)
        n = len(rows)
        assert np.array_equal(data["in_box_after"][-1], after["in_box"]) and np.array_equal(
            data["in_box_after"][:-1], data["in_box"][1:]
        )
        assert np.array_equal(data["action"][:-1], data["last_action"][1:])
        assert np.array_equal(data["action"][-1], after["last_action"])
        for k, a in images.items():
            a.flush()
            p = folder / (k + ".npy")
            offset = a.offset
            a._mmap.close()
            # 最后只保留实际动作前帧，文件头长度不变。
            with p.open("r+b") as f:
                np.lib.format.write_array_header_1_0(
                    f, dict(descr="|u1", fortran_order=False, shape=(n, 256, 256, 3))
                )
                assert f.tell() == offset
                f.truncate(offset + n * 256 * 256 * 3)
            z = np.load(p, mmap_mode="r")
            assert z.shape == (n, 256, 256, 3) and z[0].std() > 1 and z[-1].std() > 1
        assert all(np.isfinite(x).all() for x in data.values())
        assert score["steps"] == n and n <= b.max_steps
        result = dict(
            start=start,
            end=now(),
            task=task,
            seed=seed,
            inference_seed=seed,
            model=spec["model"],
            steps=n,
            profile=profile,
            mode="failure_learning",
            protocol="course-v1",
            max_steps=b.max_steps,
            diagnostic_cut=reason if not (data["term"][-1] or data["trunc"][-1]) else None,
            after_geom_pairs=pairs,
            score=score,
            verification="passed",
        )
        write(folder / "meta.json", result)
        return result
    finally:
        student.act = act
        e.close()


def capture(parent, spec):
    import torch
    from pathlib import Path
    from .. import training_precision as p

    MODEL = Path(spec["model"])
    evidence = []
    if not __debug__:
        raise RuntimeError("禁止关闭采集断言")
    from a3_dual_arm_sim.policies.smolvla import SmolVLAPolicyPlugin
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    assert (
        torch.cuda.current_device() == 0 and torch.cuda.device_count() == 1 and p.precision_marker(MODEL)
    )
    with p.install_requested_sdpa(), torch.autocast("cuda", enabled=False):
        with p.scoped_fp32_loader(
            SmolVLAPolicy, MODEL, mode="eval", on_load=evidence.append, require_fp32=True
        ):
            student = SmolVLAPolicyPlugin(MODEL, n_action_steps=50, num_steps=25, device="cuda")
        cfg = student._policy.config
        assert (
            cfg.chunk_size,
            cfg.n_action_steps,
            cfg.num_steps,
            cfg.use_amp,
            student._state_dim,
            student._action_dim,
        ) == (50, 50, 25, False, 8, 8)
        assert evidence[0]["expert_projection_dtypes"] == {"torch.float32": 155}
        write(
            parent.parent / "precision.json",
            dict(
                evidence=evidence,
                autocast=torch.is_autocast_enabled("cuda"),
                device=str(next(student._policy.parameters()).device),
                sdpa=True,
                chunk=50,
                execute=50,
                flow=25,
                workers=1,
                precision_module=p.__file__,
            ),
        )
        return _capture(parent, student, spec)
