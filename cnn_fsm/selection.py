"""Score sparse trajectories by worst required correction before clipping."""

import numpy as np
from .grid import anchors, layout


def choose(policy, pool, pos, occ, task):
    ten = task == "sparse-exact-ten"
    sizes = (1, 2, 3, 4) if ten else (2, 4, 6, 8)
    target = anchors(layout(occ, sizes), ten)

    def score(idx):
        ref = policy.refiner.anchors[idx]
        template = anchors(layout(ref[4:], sizes), ten)
        d = pos[:2] - ref[:2] + (target - template) * [0.055, 0.0088]
        lengths = np.linalg.norm(d, axis=1)
        overflow = np.maximum(np.abs(d) - 0.095, 0).max()
        return (
            8 * overflow
            + lengths.max()
            + 0.45 * lengths.mean()
            + 0.25 * np.linalg.norm(pos[2:4] - ref[2:4])
        )

    return min(pool, key=score)
