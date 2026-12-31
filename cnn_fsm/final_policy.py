from .slots import Slots
from . import grid

"""Course-v1 policy using only initial RGB and current robot state."""
import os
import pickle
from pathlib import Path
import numpy as np
import torch
from .router import inputs, network, NAMES
from .policy import BonusPolicy
from .calibrate import edges
from .refine import Refiner, fix_segments


class Unified(BonusPolicy):
    options = {}

    def tune(self, key, default):
        return self.options.get(self.group, {}).get(key, default)

    def __init__(self, path="."):
        super().__init__(path)
        self.refiner = Refiner(path)
        self.slots = Slots(path)
        self.initial = self.refiner.model
        from .pose import Pose

        self.sparse = Pose()
        self.sparse.load_state_dict(
            torch.load(
                Path(path) / "sparse_pose.pt", map_location="cpu", weights_only=True
            )
        )
        self.sparse.eval()
        self.aux = None
        if (Path(path) / "blend.json").exists():
            import json
            from .standard import Standard

            self.blend = json.loads((Path(path) / "blend.json").read_text())
            self.aux = Standard()
            self.aux.load_state_dict(
                torch.load(
                    Path(path) / "standard.pt", map_location="cpu", weights_only=True
                )
            )
            self.aux.eval()
        self.router = network()
        self.router.load_state_dict(
            torch.load(Path(path) / "router.pt", map_location="cpu", weights_only=True)
        )
        self.router.eval()
        self.library = pickle.loads((Path(path) / "motions.pkl").read_bytes())
        for r in self.library:
            fix_segments(r)
        self.images = np.stack([r["image"] for r in self.library])

    @torch.inference_mode()
    def plan_from_rgb(self, obs):
        self.refiner.model = self.initial
        wrist = obs["observation.images.left_wrist"]
        feat = inputs(obs["observation.images.front"], wrist)
        z = self.router(feat[None])[0]
        prob = z[: len(NAMES)].softmax(0)
        task = NAMES[int(prob.argmax())]
        self.group = task
        if (
            "missing-columns" in task
            or "partial-gaps" in task
            or "cross-column" in task
            or "sparse" in task
        ):
            guess, _ = self.refiner.estimate(feat)
            prob_slots = self.slots.predict(feat, guess).reshape(4, 20)
            counts = (prob_slots > 0.5).sum(1)
            if sorted(counts) == [1, 2, 3, 4]:
                task = "sparse-exact-ten"
            elif sorted(counts) == [2, 4, 6, 8]:
                task = "2x10-sparse-exact-twenty"
            elif np.all(counts == 8):
                task = max(
                    ("cross-column", "2x10-cross-column"),
                    key=lambda t: float(z[NAMES.index(t)]),
                )
            elif (
                (counts <= 1).any()
                and (counts >= 19).sum() in [2, 3]
                and ((counts <= 1) | (counts >= 19)).all()
            ):
                task = ("2x10-" if task.startswith("2x10") else "") + "missing-columns"
            elif np.all((counts >= 12) & (counts <= 18)):
                task = ("2x10-" if task.startswith("2x10") else "") + "partial-gaps"
            if "sparse" in task:
                self.refiner.model = self.sparse
                self.geometry = "twenty" in task
            self.group = task
        if task == "bonus":
            super().plan_from_rgb(obs)
            self.plan["route"] = task
            self.adjust_bonus()
            return
        aux = None
        if self.aux is not None and task in ("2x5", "2x10"):
            est, layout, ad = self.aux.infer(feat)
            if ad > self.blend["gate"]:
                aux = est
                if max(layout, 1 - layout) > 0.98 and float(prob.max()) < 0.8:
                    task = "2x10" if layout > 0.5 else "2x5"
        self.group = task
        xy = z[-4:].numpy() / 100 + [0.10, 0.25, 0.075, 0.09]
        pool = [j for j, r in enumerate(self.library) if r["task"] == task]
        image = (feat[:, ::2, ::2] * 255).numpy()
        distance = np.abs(self.images[pool] - image).mean((1, 2, 3))
        standard = task in ("2x5", "2x10")
        if standard:
            coords = np.stack([self.library[j]["xy"] for j in pool])
            distance += np.linalg.norm(coords - xy, axis=1) * 750
        pos, occ = self.refiner.estimate(feat)
        if aux is not None:
            pos = pos + np.repeat(self.blend["weights"], 2) * (aux - pos)
        use_grid = "cross-column" in task or "sparse" in task
        if use_grid:
            occ = self.slots.predict(feat, pos)
            distance += grid.cost(self.refiner.anchors[pool], occ, task)
        if "missing-columns" in task:
            missing = counts <= 1
            for k, idx in enumerate(pool):
                entry = self.library[idx]
                xy = entry["xy"][0] - self.refiner.anchors[idx, 0]
                col = int(np.argmin(abs(np.array([-0.082, -0.023, 0.036, 0.09]) - xy)))
                if missing[col]:
                    distance[k] += 500
        distance += self.refiner.rank(pool, pos, occ, task)
        rank = self.tune("rank", 0)
        if "sparse" in task and getattr(self, "geometry", True):
            from .selection import choose

            r = self.library[choose(self, pool, pos, occ, task)]
        else:
            r = self.library[pool[int(distance.argsort()[rank])]]
        self.actions = r["action"].copy()
        self.states = r["state"]
        self.right = obs["observation.state"][8:].copy()
        self.parts_now = r["parts"]
        if standard:
            delta = np.clip(xy - r["xy"], -0.015, 0.015)
            # Blend rim calibration only if it agrees with the learned pose.
            u, v = edges(wrist)
            rim_y = np.r_[1, u, v] @ self.cal[:, 1]
            if abs(rim_y - xy[1]) < 0.002:
                delta[1] += 0.4 * (rim_y - xy[1])
        else:
            delta = None
        picks, drop = self.refiner.offsets(r, self.arm, pos, occ, delta)
        if aux is not None:
            correction = pos[:2] - self.refiner.anchors[r["idx"], :2]
            w = self.blend["weights"][0] * self.tune("aux", 0.75)
            picks = [
                np.clip((1 - w) * d + w * correction, -0.025, 0.025) for d in picks
            ]
        if use_grid:
            picks = grid.match(r, self.arm, self.refiner.anchors[r["idx"]], pos, occ)
        picks = [
            d + np.array([self.tune("px", 0), self.tune("py", 0)]) * 0.001
            for d in picks
        ]
        drop = drop + np.array([self.tune("tx", 0), self.tune("ty", 0)]) * 0.001
        self.plan = dict(
            route=task,
            confidence=float(prob.max()),
            template=r["idx"],
            slots=np.flatnonzero(occ > 0.5).tolist() if use_grid else None,
            batches=len(self.parts_now),
            pose=pos.tolist(),
            picks=np.array(picks).tolist(),
            drop=drop.tolist(),
        )
        for b, (start, pinch, check, release) in enumerate(self.parts_now):
            stop = (
                self.parts_now[b + 1][0]
                if b + 1 < len(self.parts_now)
                else len(self.actions)
            )
            delta = np.r_[picks[b], drop]
            frm = drop if b else np.zeros(2)
            ramp = np.interp(
                np.arange(start, stop),
                [start, pinch - 30, check, release - 32],
                [0, 1, 1, 2],
            )
            if self.tune("transport", use_grid):
                ramp = grid.transport(
                    self.arm, r["action"], start, pinch, release, stop
                )
            for i, t in enumerate(ramp, start):
                d = (
                    frm * (1 - t) + delta[:2] * t
                    if t <= 1
                    else delta[:2] * (2 - t) + delta[2:] * (t - 1)
                )
                dz = 0.001 * (
                    self.tune("pz", 0)
                    * np.interp(
                        i, [pinch - 40, pinch - 15, pinch + 8, check], [0, 1, 1, 0]
                    )
                    + self.tune("tz", 0)
                    * np.interp(
                        i,
                        [release - 42, release - 12, release + 6, release + 30],
                        [0, 1, 1, 0],
                    )
                )
                if np.linalg.norm(d) + abs(dz) > 0.00005:
                    self.actions[i, :7] = self.arm.shift(self.actions[i], np.r_[d, dz])
        self.plan["params"] = self.options.get(self.group, {})
        self.goto("APPROACH")
        print("plan", self.plan, flush=True)

    def adjust_bonus(self):
        if self.plan["layout"] != 0:
            return
        self.plan["params"] = self.options.get("bonus", {})
        if not self.plan["params"]:
            return
        for start, pinch, check, release in self.parts_now:
            for i in range(start, min(release + 12, len(self.actions))):
                a = np.interp(i, [start, pinch - 40, check, release - 38], [0, 1, 1, 0])
                b = np.interp(i, [check, release - 38], [0, 1])
                d = (
                    np.array(
                        [
                            a * self.tune("px", 0) + b * self.tune("tx", 0),
                            a * self.tune("py", 0) + b * self.tune("ty", 0),
                            0,
                        ]
                    )
                    * 0.001
                )
                self.actions[i, :7] = self.arm.shift(self.actions[i], d)


def make_policy():
    import json

    root = Path(os.environ.get("BONUS_MODEL", Path(__file__).resolve().parent))
    policy = Unified(root)
    policy.options = {
        k: v
        for k, v in json.loads((root / "best.json").read_text()).items()
        if "sparse" in k
    }
    return policy
