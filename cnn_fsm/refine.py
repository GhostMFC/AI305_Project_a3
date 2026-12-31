import numpy as np
import torch
from .pose import Pose, center
from pathlib import Path


class Refiner:
    def __init__(self, path):
        self.model = Pose()
        self.model.load_state_dict(
            torch.load(Path(path) / "pose.pt", map_location="cpu", weights_only=True)
        )
        self.model.eval()
        self.anchors = np.load(Path(path) / "anchors.npy")

    def estimate(self, feat):
        z = self.model(feat[None])[0]
        return center + z[:4].numpy() / 100, z[4:].sigmoid().numpy()

    def rank(self, pool, pos, occ, task):
        ref = self.anchors[pool]
        extra = 0
        if task == "2x10-sparse-exact-twenty":
            sizes = np.array([n for n, j in sparse_layout(occ)])
            extra = 4 * np.abs(ref[:, 4:].reshape(-1, 4, 20).sum(2) - sizes).sum(1)
        return (
            extra
            + 200 * np.linalg.norm(ref[:, :4] - pos, axis=1)
            + 0.65 * ((ref[:, 4:] - occ) ** 2).sum(1)
        )

    def offsets(self, r, arm, pos, occ, baseline):
        ref = self.anchors[r["idx"]]
        t = r["task"]
        shift = np.clip(pos - ref[:4], -0.022, 0.022)
        if t in ("2x5", "2x10"):
            shift[:2] = baseline[:2]
            shift[2:] = 0.85 * shift[2:] + 0.15 * baseline[2:]
        prob = occ.reshape(4, 20)
        picks = []
        used = set()
        for _, p, _, _ in r["parts"]:
            d = shift[:2].copy()
            rel = arm.fk(r["action"][p])[:2] - ref[:2]
            col = int(
                np.argmin(np.abs(np.array([-0.082, -0.023, 0.036, 0.090]) - rel[0]))
            )
            if "cross-column" in t:
                # Expert takes the first five of each run of eight.
                start = np.convolve(prob[col], np.ones(8), "valid").argmax()
                d[1] += np.clip(-0.066 + 0.0088 * start - rel[1], -0.044, 0.044)
            elif t == "2x10-sparse-exact-twenty":
                n, j = sparse_layout(occ)[col]
                center_y = (j + (n - 1) / 2 - 9.5) * 0.0088
                d[1] += np.clip(center_y - rel[1], -0.05, 0.05)
            elif t == "sparse-exact-ten":
                row = int(round(rel[1] / 0.0088 + 9.5))
                candidates = [
                    i for i in range(20) if (col, i) not in used and abs(row - i) <= 5
                ]
                if candidates:
                    j = max(
                        candidates, key=lambda i: prob[col, i] - 0.035 * abs(i - row)
                    )
                    used.add((col, j))
                    d[1] += (j - row) * 0.0088
            picks.append(d)
        return picks, shift[2:]


def sparse_layout(prob):
    from itertools import permutations

    choices = {}
    for c, row in enumerate(prob.reshape(4, 20)):
        for n in (2, 4, 6, 8):
            scores = np.convolve(2 * row - 1, np.ones(n), "valid")
            choices[c, n] = (scores.max(), int(scores.argmax()))
    sizes = max(
        permutations((2, 4, 6, 8)),
        key=lambda ns: sum(choices[c, n][0] for c, n in enumerate(ns)),
    )
    return [(n, choices[c, n][1]) for c, n in enumerate(sizes)]


def fix_segments(r):
    if r["task"] != "2x10-sparse-exact-twenty":
        return
    g = r["action"][:, 7]
    for i, (s, p, c, q) in enumerate(r["parts"]):
        hits = np.flatnonzero(g[s + 55 : q] < g[q - 1] + 0.012)
        if len(hits):
            p = int(s + 55 + hits[0])
            r["parts"][i] = (s, p, min(p + 26, q - 1), q)
