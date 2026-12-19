"""Read-only CPU preflight of teacher corrections. Never issues approvals or trains."""

from __future__ import annotations

import json
from bisect import bisect_right
from collections import Counter
from decimal import Decimal
from pathlib import Path

from .sampling import BATCH, WEIGHTS, batches, corrections, half_up, old_queue, phases
from .views import PARENT, RUN, SEED, TASK, check, export, open_dataset, probe, raw_data, read, require

__all__ = ["check", "export", "mix", "historical_rows"]


def historical_rows(receipts: Path) -> list[dict]:
    """Use only the six explicitly identified views; never scan legacy load_* directories."""
    data = read(receipts)
    contact = {83124100: 294, 83124102: 302, 83124103: 555}
    branches = {r["branch"]: r for r in data["branches"]}
    rows = []
    for c in data["candidates"]:
        r = branches[c["branch"]]
        s = c["segments"]
        require(
            r["seed"] in contact
            and r["export"]
            and s["checked"]
            and s["export"]
            and r["parent"] == c["parent"] == c["group"]
            and c["label"] == "expert_only"
            and r["cut"] == s["recovery"][0] == c["at"]
            and r["L"] == c["length"]
            and c["starts"] == [0, r["L"] - 49]
            and r["model"] == c["model"] == PARENT.as_posix(),
            "legacy candidate binding",
        )
        rows.append(
            dict(
                source_type="historical_candidate",
                experiment_id="20261218_231241",
                parent_episode_id=c["parent"],
                parent_checkpoint=c["model"],
                task=r["task"],
                profile="basic",
                environment_seed=r["seed"],
                inference_seed=r["seed"],
                branch_id=r["branch"],
                branch_type=r["branch"].rsplit("_", 1)[1],
                branch_step=r["cut"],
                first_error_step=contact[r["seed"]],
                first_error_basis="historical suspected insertion contact; not a new diagnosis",
                failure_phase="pick",
                completed_batches_before_takeover=len(r["done"]) // 5,
                delivered_before_takeover=len(r["done"]),
                held_before_takeover=len(r["held"]),
                recovery_end_step=s["recovery"][1],
                expert_suffix_length=r["L"],
                legal_starts=r["L"] - 49,
                physics_verification=s,
                final_success=r["success"],
                safety_termination=r["safety"],
                approval_id=None,
                dataset_path=c["path"],
                branch_path=c["raw"],
            )
        )
    require(
        len(rows) == len({r["branch_id"] for r in rows}) == 6
        and Counter(r["environment_seed"] for r in rows) == dict.fromkeys(contact, 2),
        "historical six",
    )
    return rows


def _prepare(rows, offset):
    parents, seeds, prepared = {}, {}, []
    for key in ("branch_path", "dataset_path"):
        require(
            all(Path(r[key]).is_absolute() for r in rows)
            and len({Path(r[key]).resolve(strict=True) for r in rows}) == len(rows),
            key,
        )
    for row in rows:
        branch = Path(row["branch_path"])
        rec, _, grip = raw_data(branch)
        parent = row["parent_episode_id"]
        identity = (rec["parent"], rec["seed"])
        require(
            parents.setdefault(parent, identity) == identity
            and seeds.setdefault(rec["seed"], parent) == parent,
            "parent split or merge",
        )
        end = next(
            (i for i, phase in rec["phases"] if phase == "SELECT_COOKIE" and i > rec["cut"]),
            rec["steps"],
        )
        require(
            row["branch_step"] == rec["cut"]
            and row["recovery_end_step"] == end
            and row["expert_suffix_length"] == rec["L"]
            and row["environment_seed"] == rec["seed"]
            and row["task"] == rec["task"]
            and row["profile"] == rec.get("profile", "basic")
            and row["branch_type"] == rec.get("side", rec["branch"].rsplit("_", 1)[-1])
            and row["parent_checkpoint"] == rec["model"]
            and row["final_success"] is True
            and row["safety_termination"] is False,
            "manifest vs physical evidence",
        )
        labels, anchor = phases(grip, rec["cut"])
        prepared.append(dict(row, offset=offset, labels=labels, tail_anchor=anchor))
        offset += rec["L"]
    return prepared


def _verify_batch(ds, indices, sources, prepared, selected):
    import numpy as np
    import pyarrow.parquet as pq

    batch, shapes = probe(ds, indices)
    for j, idx in enumerate(indices):
        si = bisect_right(ds._offsets, idx) - 1
        local = idx - ds._offsets[si]
        require(batch["index"][j].item() == local, "source-local index mismatch")
        if si >= len(sources):
            row = prepared[si - len(sources)]
            root = Path(row["branch_path"])
            action = np.load(root / "action.npy", mmap_mode="r")[local : local + 50, :8].astype(
                "float32"
            )
            state = np.load(root / "state.npy", mmap_mode="r")[local, :8].astype("float32")
            task, frame = TASK, local
        else:
            ep = batch["episode_index"][j].item()
            row = selected[si, ep]
            require(row["source_start"] <= local <= row["source_end"] - 50, "old episode crossing")
            table = pq.read_table(
                Path(sources[si]["path"]) / "data",
                columns=["index", "action", "observation.state"],
                filters=[("index", ">=", local), ("index", "<", local + 50)],
            ).sort_by("index")
            require(table["index"].to_pylist() == list(range(local, local + 50)), "old raw indices")
            action, state = table["action"].to_pylist(), table["observation.state"][0].as_py()
            task, frame = row["instruction"], local - row["source_start"]
        require(
            batch["frame_index"][j].item() == frame
            and batch["task"][j] == task
            and np.array_equal(batch["action"][j].numpy(), action)
            and np.array_equal(batch["observation.state"][j, 0].numpy(), state),
            "mixed raw verification",
        )
    return dict(indices=indices, device="cpu", shapes=shapes, padding=False, raw_verified=True)


def mix(rows: list[dict], dest: Path, total: int, regression: bool, *, tail_ratio=0.0) -> dict:
    require(type(total) is int and total > 0 and type(regression) is bool, "sample count or regression")
    dest = Path(dest).resolve()
    require(not dest.exists(), "fresh mix destination required")
    manifest = read(RUN / "manifest.json")
    sources = manifest["source_offsets"]
    selected = {(r["source_index"], r["dataset_episode_id"]): r for r in manifest["selected_episodes"]}
    require(
        len(selected) == 940
        and sum(r["legal_starts"] for r in selected.values()) == 699044
        and {r["seed"] for r in selected.values()}.isdisjoint(r["environment_seed"] for r in rows),
        "043691 source identity or overlap",
    )
    base = sum(s["frames"] for s in sources)
    prepared = _prepare(rows, base)
    ratio = Decimal("0.9" if regression else "0.8")
    requested = total - half_up(total * ratio)
    new, tails, capacity = corrections(prepared, requested, tail_ratio)
    require(len(set(new)) == len(new), "correction repeated")
    plan = list(batches(old_queue(manifest), new, total, ratio))
    offsets = [r["offset"] for r in prepared]
    parents, sides, stages = Counter(), Counter(), Counter()
    for idx in new:
        row = prepared[bisect_right(offsets, idx) - 1]
        i = idx - row["offset"]
        boundary = row["recovery_end_step"] - row["branch_step"]
        require(
            0 <= i <= row["expert_suffix_length"] - 50
            and (i >= boundary if idx in tails else i + 50 <= boundary),
            "crossing recovery boundary",
        )
        parents[row["parent_episode_id"]] += 1
        sides[row["branch_id"]] += 1
        stages[row["labels"][i]] += 1
    chosen = next((b for b in plan if min(b) < base <= max(b)), None)
    mixed = None
    if chosen:
        ds = open_dataset(
            [s["path"] for s in sources] + [r["dataset_path"] for r in prepared], len(sources)
        )
        require(
            ds._offsets == [s["frame_offset"] for s in sources] + offsets
            and ds._lengths
            == [s["frames"] for s in sources] + [r["expert_suffix_length"] for r in prepared],
            "source size or offset mismatch",
        )
        for (si, ep), r in selected.items():
            meta = ds.datasets[si].meta.episodes
            require(
                (meta["dataset_from_index"][ep], meta["dataset_to_index"][ep])
                == (r["source_start"], r["source_end"]),
                "old metadata boundary",
            )
        mixed = _verify_batch(ds, chosen, sources, prepared, selected)
    old = [idx for b in plan for idx in b if idx < base]
    require(len(old) + len(new) == total, "plan count")
    reason = (
        "no mixed batch available"
        if not mixed
        else "balanced unique recovery capacity; old data filled shortfall"
        if len(new) < requested
        else None
    )
    report = dict(
        ok=bool(mixed),
        regression=regression,
        old_ratio=float(ratio),
        total=total,
        requested_total=total,
        requested_new=requested,
        actual_old_ratio=len(old) / total,
        actual_new_ratio=len(new) / total,
        capacity=capacity,
        blocked_reason=reason,
        old_samples=len(old),
        new_samples=len(new),
        batches=len(plan),
        batch_size=BATCH,
        parent_counts=dict(parents),
        branch_counts=dict(sides),
        unique_new=len(set(new)),
        repeat_rate=0.0,
        old_repeats=len(old) - len(set(old)),
        phase_weights=WEIGHTS,
        new_phase_counts=dict(stages),
        tail_samples=len(tails),
        tail_ratio_limit=float(tail_ratio),
        manifest_path=str(dest / "manifest.json"),
        plan_path=str(dest / "plan.json"),
        mixed_batch=mixed,
        training_started=False,
        launch_authorized=False,
        seed=SEED,
    )
    dest.mkdir(parents=True, exist_ok=False)
    for name, obj in [
        (
            "manifest",
            dict(
                old_manifest=str(RUN / "manifest.json"),
                parent_checkpoint=PARENT.as_posix(),
                source_offsets=sources,
                corrections=prepared,
            ),
        ),
        ("plan", dict(batches=plan, new_start=base, ordinary_indices=sorted(tails))),
        ("report", report),
    ]:
        with (dest / (name + ".json")).open("x", encoding="utf-8") as out:
            json.dump(obj, out, ensure_ascii=False, allow_nan=False, indent=2)
    return report
