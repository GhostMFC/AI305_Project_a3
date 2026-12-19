"""Deterministic CPU plans. Half-open ranges throughout; only expert actions are labels."""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from decimal import Decimal

from ..replay_sampler import half_up
from .views import SEED, require

WEIGHTS = dict(normal=1, pick=1, lift=1, transport=1, place=1, retreat=3)
BATCH = 16


def phases(gripper, cut):
    """Carry the prefix's hysteresis through takeover; never sample the prefix."""
    n = len(gripper)
    require(0 <= cut <= n - 50, "no complete expert window")
    events = []
    for i, value in enumerate(gripper):
        if float(value) >= 0.37 if len(events) % 2 else float(value) <= 0.36:
            events.append(i)
    labels = ["normal"] * n
    previous = 0
    for j in range(0, len(events), 2):
        close = events[j]
        release = events[j + 1] if j + 1 < len(events) else None
        stop = n if release is None else release + 1
        for i in range(max(previous, close - 32), stop):
            if i <= close:
                labels[i] = "pick"
            elif release is not None and i >= release - 32:
                labels[i] = "place"
            elif i <= close + 20:
                labels[i] = "lift"
            else:
                labels[i] = "transport"
        previous = stop
    anchor = False
    if events and len(events) % 2 == 0:
        labels[previous:] = ["retreat"] * (n - previous)
        anchor = events[-1] - 32 >= n - 49
        if anchor:
            labels[n - 50] = "place"
    return labels[cut : n - 49], anchor


def _rng(*parts):
    seed = SEED
    for part in parts:
        for char in str(part):
            seed = (seed * 1000003 + ord(char)) & 0x7FFFFFFF
    return random.Random(seed)


def old_queue(manifest):
    """Recreate 005006/sampler355 task queues without importing its process-level scripts."""
    pools = defaultdict(lambda: defaultdict(list))
    sources, rows = manifest["source_offsets"], manifest["selected_episodes"]
    require(
        manifest["task_interleaving"]["stage_weights"] == list(WEIGHTS.values())
        and manifest["task_interleaving"]["seed"] == SEED,
        "old sampler contract",
    )
    offset = 0
    for i, source in enumerate(sources):
        require((source["source_index"], source["frame_offset"]) == (i, offset), "source offset")
        offset += source["frames"]
    prev = 0
    for row in sorted(rows, key=lambda r: r["global_start"]):
        si, base, length = row["source_index"], row["global_start"], row["length"]
        src = sources[si]
        require(
            row["source_path"] == src["path"]
            and prev <= base == src["frame_offset"] + row["source_start"]
            and row["source_start"] >= 0
            and row["source_end"] == row["source_start"] + length <= src["frames"]
            and row["legal_starts"] == length - 49 > 0,
            "old episode boundary",
        )
        prev = base + length
        cursor = 0
        for w in row["windows"]:
            if not w["legal_starts"]:
                continue
            a, b = w["legal_starts"]
            require(cursor == a < b <= length - 49 and w["stage"] in WEIGHTS, "old stage gap")
            if w["tail_anchor"]:
                require(w["stage"] == "place" and (a, b) == (length - 50, length - 49), "tail_anchor")
            pools[row["task"], row["profile"], si][w["stage"]].extend(range(base + a, base + b))
            cursor = b
        require(cursor == length - 49, "old coverage")
    queues = {"2x5": [], "2x10": []}
    for (task, level, si), pool in sorted(pools.items()):
        size = sum(map(len, pool.values()))
        den = sum(len(pool[k]) * w for k, w in WEIGHTS.items())
        parts = {k: divmod(size * len(pool[k]) * w, den) for k, w in WEIGHTS.items()}
        quota = {k: a for k, (a, _) in parts.items()}
        for k in sorted(parts, key=lambda k: (-parts[k][1], k))[: size - sum(quota.values())]:
            quota[k] += 1
        local = []
        for k, count in quota.items():
            if count:
                rounds, rest = divmod(count, len(pool[k]))
                local.extend(pool[k] * rounds)
                local.extend(_rng(task, level, si, 0, k, "remainder").sample(pool[k], rest))
        _rng(task, level, si, 0, "partition_frame").shuffle(local)
        queues[task].extend(local)
    for task, queue in queues.items():
        _rng(task, 0, "task_merge").shuffle(queue)
    small = (len(queues["2x5"]) + BATCH - 1) // BATCH
    steps = small + (len(queues["2x10"]) + BATCH - 1) // BATCH
    cursors = Counter()
    for i in range(steps):
        t = "2x5" if (i + 1) * small // steps > i * small // steps else "2x10"
        yield from queues[t][cursors[t] : cursors[t] + BATCH]
        cursors[t] += BATCH


def corrections(rows, requested, tail_ratio=0.0):
    """Balanced draws without replacement, one ordinary tail per parent at most."""
    ratio = Decimal(str(tail_ratio))
    require(ratio.is_finite() and 0 <= ratio < 1, "tail_ratio must be in [0,1)")
    groups = defaultdict(dict)
    for r in rows:
        side = r["branch_type"]
        parent = r["parent_episode_id"]
        require(side in ("near", "far") and side not in groups[parent], "duplicate branch side")
        groups[parent][side] = r
    require(groups, "no corrections")
    parents = sorted(groups)
    recovery, ordinary = {}, {}
    for parent, pair in groups.items():
        if len(pair) == 2:
            require(pair["far"]["branch_step"] < pair["near"]["branch_step"], "branch order")
        else:
            require(next(iter(pair.values())).get("approval_id"), "unapproved singleton")
        halves = []
        for side in ("near", "far"):
            if side not in pair:
                continue
            row = pair[side]
            end = row["recovery_end_step"] - row["branch_step"]
            length = row["expert_suffix_length"]
            require(0 < end <= length and row["legal_starts"] == length - 49, "recovery boundary")

            def draws(indices, section):
                rng = _rng(parent, side, section)
                # Weighted random ordering without replacement (exponential race).
                return sorted(
                    (row["offset"] + i for i in indices),
                    key=lambda x: rng.expovariate(WEIGHTS[row["labels"][x - row["offset"]]]),
                )

            halves.append(draws(range(end - 49), "recovery"))
            if side == "near" or len(pair) == 1:
                ordinary[parent] = draws(range(end, length - 49), "ordinary")
        if len(halves) == 1:
            recovery[parent] = halves[0]
            continue
        if len(halves[1]) > len(halves[0]):
            halves.reverse()
        a, b = halves
        recovery[parent] = [idx for ab in zip(a, b) for idx in ab] + a[len(b) : len(b) + 1]
    # Integer quotas: only the last incomplete parent round may differ by one.
    capacity = min(map(len, recovery.values())) * len(parents)
    parents.sort(key=lambda p: -len(recovery[p]))
    capacity += sum(len(recovery[p]) > capacity // len(parents) for p in parents)
    tail_capacity = min(map(len, ordinary.values())) * len(parents)
    tail = min(tail_capacity, int(requested * ratio), int(capacity * ratio / (1 - ratio)))
    count = min(requested - tail, capacity)

    def round_robin(pool, n):
        return [pool[parents[i % len(parents)]][i // len(parents)] for i in range(n)]

    result = round_robin(recovery, count)
    tails = round_robin(ordinary, tail)
    for i, idx in enumerate(tails):
        result.insert((i + 1) * (count + tail) // tail - 1, idx)
    return result, set(tails), capacity


def batches(old, new, total, ratio):
    from itertools import islice

    old = iter(old)
    used = 0
    constrained = len(new) < total - half_up(total * ratio)
    for start in range(0, total, BATCH):
        end = min(total, start + BATCH)
        cumulative = (
            half_up(Decimal(end) * len(new) / total) if constrained else end - half_up(end * ratio)
        )
        chunk = new[used:cumulative]
        used = cumulative
        indices = list(islice(old, end - start - len(chunk))) + chunk
        require(len(indices) == end - start, "old pool exhausted")
        yield indices
