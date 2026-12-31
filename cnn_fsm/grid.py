import numpy as np
from itertools import permutations


def layout(prob, sizes):
    scores = {}
    for col, row in enumerate(prob.reshape(4, 20)):
        for n in sizes:
            values = np.convolve(2 * row - 1, np.ones(n), "valid")
            scores[col, n] = (values.max(), int(values.argmax()))
    ns = max(
        permutations(sizes),
        key=lambda ns: sum(scores[c, n][0] for c, n in enumerate(ns)),
    )
    return [(n, scores[c, n][1]) for c, n in enumerate(ns)]


def anchors(groups, ten):
    if ten:
        return np.array(
            [(c, j + k) for c, (n, j) in enumerate(groups) for k in range(n)]
        )
    return np.array(
        [
            (c, j + (n - 1) / 2)
            for c, (n, j) in sorted(
                enumerate(groups), key=lambda x: [8, 2, 6, 4].index(x[1][0])
            )
        ]
    )


def match(r, arm, ref, pos, prob):
    t = r["task"]
    if "cross-column" in t:
        starts = [
            np.convolve(row, np.ones(8), "valid").argmax()
            for row in prob.reshape(4, 20)
        ]
        old = [np.flatnonzero(row)[0] for row in ref[4:].reshape(4, 20)]
        return [
            pos[:2] - ref[:2] + [0, 0.0088 * (starts[c] - old[c])]
            for c in range(len(r["parts"]))
        ]
    ten = t == "sparse-exact-ten"
    sizes = (1, 2, 3, 4) if ten else (2, 4, 6, 8)
    new = anchors(layout(prob, sizes), ten)
    old = anchors(layout(ref[4:], sizes), ten)
    if ten:
        # Preserve per-column removal order when transferring a single-cookie grasp.
        open_ids = list(range(10))
        order = []
        for _, p, _, _ in r["parts"]:
            rel = arm.fk(r["action"][p])[:2] - ref[:2]
            distances = np.linalg.norm(
                (old - [1.5, 9.5]) * [0.055, 0.0088] - rel, axis=1
            )
            idx = min(open_ids, key=lambda i: distances[i])
            order.append(idx)
            open_ids.remove(idx)
        old, new = old[order], new[order]
    offsets = pos[:2] - ref[:2] + (new - old) * [0.055, 0.0088]
    return [np.clip(d, -0.095, 0.095) for d in offsets]


def cost(refs, occ, task):
    if "cross-column" in task:
        a = np.array(
            [
                np.convolve(row, np.ones(8), "valid").argmax()
                for row in occ.reshape(4, 20)
            ]
        )
        b = refs[:, 4:].reshape(-1, 4, 20).argmax(2)
        diff = (a - b)[:, : 4 if "2x10" in task else 2]
        return 0.25 * (diff**2).sum(1)
    ten = task == "sparse-exact-ten"
    sizes = (1, 2, 3, 4) if ten else (2, 4, 6, 8)
    a = anchors(layout(occ, sizes), ten)
    b = np.stack([anchors(layout(r[4:], sizes), ten) for r in refs])
    return 0.2 * (((a - b) * [8, 1]) ** 2).sum((1, 2))


def transport(arm, actions, start, pinch, release, stop):
    # Make the lateral correction while moving horizontally above the bins.
    # Keep it constant through insertion, grasp and vertical lift.
    points = np.array([arm.fk(q)[:2] for q in actions[start : release + 1]])
    phases = []
    for s, e in [(0, pinch - start), (pinch - start, release - start)]:
        axis = points[e] - points[s]
        u = (points[s:e] - points[s]) @ axis / max(axis @ axis, 1e-8)
        phases.append(np.maximum.accumulate(np.clip((u - 0.025) / 0.95, 0, 1)))
    return np.r_[phases[0], 1 + phases[1], np.full(stop - release, 2.0)]
