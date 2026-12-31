"""Vision-conditioned motion primitives. No access to the simulator or seed."""

from .arm import Arm
from .calibrate import edges
import pickle
from pathlib import Path
import numpy as np
import torch
from .vision import Vision, group, crop


def segments(ref):
    """One (start, pinch, check, release) segment per predicted nonempty deficit."""
    g = ref["action"][:, 7]
    start = 0
    parts = []
    for count in ref["counts"]:
        n = 5 - count
        if not n:
            continue
        low = max(0.003, 0.28 + (n - 5) * 0.0063 / 0.085)
        pinch = start + np.flatnonzero(g[start:] < low + 0.016)[0]
        opening = np.flatnonzero(np.diff(g[pinch:]) > 0.008)
        release = pinch + int(opening[0]) + 1 if len(opening) else len(g) - 1
        parts.append((start, pinch, min(pinch + 26, release - 1), release))
        start = release + 12
    return parts


class BonusPolicy:
    action_mode = "joint_position"
    requires_cameras = True

    def __init__(self, path="."):
        self.arm = Arm()
        self.cal = np.load(Path(path) / "source.npy")
        self.model = Vision()
        self.model.load_state_dict(
            torch.load(Path(path) / "vision.pt", map_location="cpu", weights_only=True)
        )
        self.model.eval()
        self.refs = pickle.loads((Path(path) / "references.pkl").read_bytes())
        self.parts = [segments(r) for r in self.refs]
        self.reset()

    def reset(self, context=None):
        self.phase_name = "OBSERVE"
        self.i = 0
        self.events = []
        self.batch = 0
        self.retries = 0
        self.wait = 0
        self.plan = {}

    def goto(self, name):
        self.phase_name = name
        self.events.append((self.i, name))

    @torch.inference_mode()
    def plan_from_rgb(self, obs):
        front = obs["observation.images.front"]
        wrist = obs["observation.images.left_wrist"].astype(float)
        z = self.model(crop(front)[None])[0].numpy()
        layout = int(z[:3].argmax())
        count = z[3:5].clip(0, 5) if layout == 0 else np.zeros(2)
        pos = np.array([z[5] / 50 + 0.09, z[6] / 100 + 0.10])
        angle = z[7:] / max(np.linalg.norm(z[7:]), 1e-6)
        roi = front[65:193, :128].astype(float)

        def missing(img):
            u, v = map(round, edges(img))
            roi = img[v - 24 : v - 13, u - 41 : u - 17].astype(float)
            return bool(roi.size and np.mean(roi[:, :, 0] - roi[:, :, 2] > 40) < 0.22)

        gap = missing(wrist)

        def rank(r):
            u = np.array(r["pose"])
            return (
                12 * (layout == 0 and gap != missing(r["wrist"]))
                + 50 * np.sum((count - r["counts"]) ** 2)
                + np.linalg.norm(pos - u[:2]) * 450
                + np.linalg.norm(angle - u[2:]) * 10
                + np.abs(roi - r["front"]).mean() * 0.18
            )

        pool = [k for k, r in enumerate(self.refs) if group(r) == layout]
        k = min(pool, key=lambda j: rank(self.refs[j]))
        r = self.refs[k]
        self.parts_now = self.parts[k]
        self.actions = r["action"].copy()
        self.states = r["state"]
        self.right = obs["observation.state"][8:].copy()
        self.plan = dict(
            layout=layout,
            gap=gap,
            columns=count.tolist(),
            template=r["idx"],
            batches=[5 - n for n in r["counts"] if n < 5],
            sources=[],
        )
        # Fit a source box translation from wrist rim pixels. Use a separate
        # kinematic model so redundancy in the 7-DOF arm does not bias transfer.
        origin = np.r_[1, edges(wrist)] @ self.cal
        base = np.r_[1, edges(r["wrist"])] @ self.cal
        first = self.arm.fk(self.actions[self.parts_now[0][1]])[:2]
        if self.plan["batches"][0] == 5 and np.linalg.norm(first - base) < 0.004:
            base = first
        delta = np.clip(origin - base, -0.02, 0.02)
        self.plan.update(source_xy=origin.tolist(), delta=delta.tolist())
        self.plan.pop("sources")
        for b, (start, pinch, check, release) in enumerate(self.parts_now):
            target = (
                pos - np.asarray(r["pose"][:2])
                if layout != 1 or b == 0
                else np.zeros(2)
            )
            target = np.clip(target, -0.01, 0.01)
            for i in range(start, min(release + 12, len(self.actions))):
                alpha = np.interp(
                    i, [start, pinch - 31, check, release - 30], [0, 1, 1, 0]
                )
                beta = np.interp(i, [check, release - 32], [0, 1])
                diff = np.r_[alpha * delta + beta * target, 0]
                self.actions[i, :7] = self.arm.shift(self.actions[i], diff)
        self.goto("APPROACH")
        print("plan", self.plan, flush=True)

    def act(self, observation, task=""):
        q = observation["observation.state"][:8]
        if self.phase_name == "OBSERVE":
            self.plan_from_rgb(observation)
        if self.phase_name == "HOLD":
            return self.last.copy()
        start, pinch, check, release = self.parts_now[self.batch]
        if self.phase_name == "RETRY":
            self.i -= 1
            if self.i <= pinch - 35:
                self.goto("APPROACH")
            cmd = self.actions[self.i].copy()
            cmd[7] = self.actions[pinch - 35, 7]
        else:
            if self.i == pinch - 25:
                self.goto("CLOSE")
            if self.i == pinch:
                self.goto("LIFT")
            if self.i == check:
                err = float(q[7] - self.states[self.i, 7])
                self.events.append((self.i, "grip_error", err))
                if err < -0.018 and self.retries < 1:
                    self.retries += 1
                    # A different insertion line on the second attempt.
                    for j in range(pinch - 35, check + 1):
                        amount = np.interp(
                            j, [pinch - 35, pinch - 24, pinch, check], [0, 1, 1, 0]
                        )
                        self.actions[j, :7] = self.arm.shift(
                            self.actions[j], np.array([0, 0.0015 * amount, 0])
                        )
                    self.goto("RETRY")
                    return self.last.copy()
                if err < -0.018:
                    self.goto("HOLD")
                    return self.last.copy()
                self.goto("TRANSFER")
            if self.i == release - 28:
                self.goto("ALIGN_PLACE")
            if self.i == release:
                self.goto("RELEASE")
            cmd = self.actions[self.i].copy()
            self.i += 1
            if (
                self.batch + 1 < len(self.parts_now)
                and self.i == self.parts_now[self.batch + 1][0]
            ):
                self.batch += 1
                self.retries = 0
                self.goto("APPROACH")
            if self.i >= len(self.actions):
                self.goto("HOLD")
        self.last = np.concatenate((cmd, self.right))
        return self.last.copy()

    def close(self):
        pass
