"""回放父轨迹的实际动作，从指定动作前帧交给专家。"""

import json
from pathlib import Path

import numpy as np

from ..contract import now_text
from .resume import CAPACITY, PROFILES, require, resume
from .verification import PROBE_KEYS, check_batches, check_point, frame_error, physical_rounds


def screen_many(parent, steps, done, held):
    keys = "in_box columns finger contact cookie_pos grip_box box_contact safety last_action"
    with np.load(Path(parent) / "steps.npz") as data:
        trace = {key: data[key] for key in keys.split()}
    result = {}
    for t in steps:
        try:
            check_point(trace, t, done, held)
            result[t] = dict(ok=True, reason="held_five" if held else "no_contact")
        except (ValueError, TypeError, IndexError) as exc:
            result[t] = dict(ok=False, reason=str(exc))
    return result


def _compare(row, data, t, errors):
    for key in PROBE_KEYS:
        value = np.asarray(row[key], float)
        original = data[key][t]
        require(value.shape == original.shape, "回放形状不符：" + key)
        err = float(np.max(abs(value - original), initial=0))
        errors[key] = max(err, errors.get(key, 0))
        require(err <= 1e-7, f"回放偏差 {t} {key}: {err}")
    if t:
        require(np.array_equal(row["last_action"], data["action"][t - 1]), "实际动作回放偏差")
        errors["applied"] = 0.0


def _execute(parent, out, rec, data):
    from a3_dual_arm_sim.data.collect_smolvla_dagger_cli import GateState, TakeoverPolicy, STALL_DEFAULTS
    from .capture import bench, CAMS, probe

    if rec.get('physics_only'):
        CAMS = ()
    cut = rec["cut"]
    rows, phases = [], []
    frames = {camera: [] for camera in CAMS}

    class Prefix:
        def bind_env(self, env):
            pass

        def reset(self, context):
            self.t = 0

        def act(self, obs, task):
            command = data["action"][self.t].copy()
            self.t += 1
            return command

    class Policy(TakeoverPolicy):
        def act(self, obs, task):
            t = self.step
            row, _ = probe(self.env, obs)
            rows.append(row)
            if t <= cut:
                _compare(row, data, t, rec["errors"])
                if t < cut:
                    return super().act(obs, task)
                # 原门控从 1 计数；不能先执行父轨迹的第 cut 个动作。
                require(t + 1 == self.cfg["force_at"], "接管步错位")
                rec["replay"] = True
                rec["frame_mae"] = {
                    k: frame_error(parent, k, t, obs["observation.images." + k]) for k in CAMS
                }
                self.expert = resume(self.env, rec["task"], rec["seed"], rec["done"], rec["held"], rec)
                self.gate.taken = True
                self.gate.takeover_step = t + 1
                rec["takeover"] = True
            require(t - cut < 1500, "超过专家后缀上限")
            for k in CAMS:
                frames[k].append(obs["observation.images." + k].copy())
            phase = self.expert.phase.name
            if not phases or phases[-1][1] != phase:
                phases.append([t, phase])
            self.step += 1
            cmd = np.asarray(self.expert.act(obs, task), float).copy()
            require(cmd.shape == (14,) and np.isfinite(cmd).all(), "专家命令异常")
            # 右臂零增量使官方 IK 保持上一指令，不用受重力影响的测量值。
            cmd[7:13] = 0
            cmd[13] = 2 * row["last_action"][15] - 1
            return cmd

    b = bench(rec["task"], rec["profile"])
    policy = Policy(Prefix(), GateState(), dict(STALL_DEFAULTS, force_at=rec["force_at"]), 20)
    env = b.create_env(render_cameras=bool(CAMS))
    try:
        score = b.run_episode(policy, rec["seed"], env=env).to_dict()
        rec.update(
            {
                k: score.get(k)
                for k in ("steps", "success", "cookies_in_target", "failure_reason", "safety_reason")
            }
        )
        require(rec["takeover"] and len(rows) == score["steps"] > cut, "未完成接管")
        expert = policy.expert
        rec.update(
            phase=expert.phase.name,
            reason=expert.failure_reason,
            reports=expert.batch_reports,
            phases=phases,
            safety=bool(env._safety_stop),
        )
        # 终止帧仅用来取得最后一次实际动作与物理结果，不导出为标签。
        final, _ = probe(
            env,
            {
                "observation.state": env.current_joint_action,
                "observation.eef_pose": np.zeros_like(rows[-1]["eef"]),
                "safety_stop": env._safety_stop,
            },
        )
        rows.append(final)
    finally:
        env.close()
    d = {k: np.asarray([row[k] for row in rows]) for k in PROBE_KEYS}
    np.savez(out / "physics.npz", **d)
    actual = d["last_action"][1:]
    length = len(actual) - cut
    delta = abs(np.diff(d["last_action"][cut:], axis=0))
    rec.update(
        rounds=physical_rounds(d, rec["success"]),
        L=length,
        starts=max(0, length - 49),
        first_delta=delta[0].tolist(),
        max_delta=delta.max(0).tolist(),
        right_drift=float(abs(actual[cut:, 8:] - d["last_action"][cut, 8:]).max()),
    )
    require(
        rec["success"]
        and not rec["safety"]
        and not d["safety"].any()
        and not rec["safety_reason"]
        and not rec["failure_reason"]
        and rec["cookies_in_target"] == 2 * CAPACITY[rec["task"]]
        and d["hold"][-1] >= 5,
        "官方未成功或不安全",
    )
    require(rec["right_drift"] < 1e-6 and delta[:, :7].max() <= 0.050001, "右臂漂移或左臂跳变")
    require(
        actual.shape == (len(rows) - 1, 16)
        and d["state"].shape == (len(rows), 16)
        and all(np.isfinite(x).all() for x in d.values()),
        "实际轨迹异常",
    )
    check_batches(d, rec)
    rec["chain_ok"] = True
    if rec.get('physics_only'):
        return
    require(length >= 50, "后缀不足一块")
    np.save(out / "state.npy", d["state"][cut:-1])
    np.save(out / "action.npy", actual[cut:])
    for k in CAMS:
        require(len(frames[k]) == length, "相机帧数不符")
        np.save(out / (k + ".npy"), np.stack(frames.pop(k)))
    rec["export"] = True


def _native(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def recover(parent: Path, out: Path, point: dict, *, physics_only=False) -> dict:
    parent, out = Path(parent), Path(out)
    meta = json.loads((parent / "meta.json").read_text(encoding="utf-8"))
    cut = point["step"]
    out.mkdir()
    rec = dict(
        start=now_text(), physics_only=physics_only,
        parent=str(parent),
        branch=out.name,
        side=point["side"],
        task=meta["task"],
        seed=meta["seed"],
        profile=meta["profile"],
        model=meta["model"],
        instruction="Fill the target box.",
        cut=cut,
        done=point["done"],
        held=point["held"],
        protected=False,
        replay=False,
        takeover=False,
        errors={},
        chain_ok=False,
        export=False,
    )
    try:
        require(rec["task"] in CAPACITY and rec["profile"] in PROFILES, "未知任务或难度")
        require(type(cut) is int and 0 <= cut < meta["steps"], "动作前步号越界")
        with np.load(parent / "steps.npz") as source:
            data = {k: source[k] for k in [*PROBE_KEYS, "action", "chunk_start"]}
        require(data["action"].shape == (meta["steps"], 16), "父轨迹不是实际16维动作")
        rec.update(force_at=cut + 1, chunk_start=int(data["chunk_start"][cut]))
        check_point(data, cut, rec["done"], rec["held"])
        # 检测器返回的是排序后的集合；按历史实际入盒批次恢复顺序。
        prefix = physical_rounds({k: v[: cut + 1] for k, v in data.items()}, False)
        delivered = [i for batch in prefix if batch["ok"] for i in batch["new"]]
        require(sorted(delivered) == sorted(rec["done"]), "前缀未证明整批交付")
        rec["done"] = delivered
        _execute(parent, out, rec, data)
    except Exception as exc:
        rec.update(error=f"{type(exc).__name__}: {exc}", export=False)
    rec["end"] = now_text()
    text = json.dumps(rec, default=_native, ensure_ascii=False, allow_nan=False, indent=2)
    with (out / "receipt.json").open("x", encoding="utf-8") as f:
        f.write(text + "\n")
    return json.loads(text)
