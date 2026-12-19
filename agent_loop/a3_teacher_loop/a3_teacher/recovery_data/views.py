"""One real, unpadded expert-only episode per view. No policy or optimizer is run."""

from __future__ import annotations

import json
from pathlib import Path

RUN = Path("/data/PROJECT/runs/independent/20261218_005006")
PARENT = RUN / "train/checkpoints/043691/pretrained_model"
CAMS = ("front", "left_wrist", "right_wrist")
TASK = "Fill the target box."
IMAGES = {c: "observation.images." + c for c in CAMS}
SEED = 1141919


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def raw_data(branch):
    import numpy as np

    rec = read(branch / "receipt.json")
    cut, n = rec["cut"], rec["L"]
    require(
        type(cut) is int
        and cut >= 0
        and type(n) is int
        and n >= 50
        and rec["steps"] == cut + n
        and rec["starts"] == n - 49,
        "suffix interval",
    )
    require(
        all(rec[k] is True for k in ("success", "export", "replay", "takeover", "chain_ok"))
        and rec["safety"] is False
        and rec["protected"] is False
        and not rec.get("error")
        and rec["instruction"] == TASK
        and rec["model"] == str(PARENT)
        and rec["task"] in ("2x5", "2x10")
        and rec["cookies_in_target"] == (10 if rec["task"] == "2x5" else 20)
        and rec["seed"] > 9,
        "not a successful exportable 043691 correction",
    )
    raw = {
        k: np.load(branch / (k + ".npy"), mmap_mode="r", allow_pickle=False)
        for k in ("state", "action", *CAMS)
    }
    with np.load(branch / "physics.npz", allow_pickle=False) as p:
        applied = p["last_action"]
        require(
            applied.shape == (cut + n + 1, 16)
            and not p["safety"].any()
            and np.isfinite(applied).all()
            and np.max(np.abs(applied[cut + 1 :, 8:] - applied[cut, 8:])) < 1e-6,
            "unsafe or drifting right arm",
        )
        for k, evidence in [("state", p["state"][cut:-1]), ("action", applied[cut + 1 :])]:
            a = raw[k]
            require(
                a.dtype.kind == "f" and a.shape == (n, 16) and np.array_equal(a, evidence),
                f"{k}: misaligned physics record",
            )
            if k == "state":
                first_state = a[0].copy()
            raw[k] = a[:, :8].astype(np.float32)
            require(np.isfinite(a).all() and np.isfinite(raw[k]).all(), f"{k}: nonfinite")
    parent = Path(rec["parent"])
    meta = read(parent / "meta.json")
    require(
        meta["profile"] in ("basic", "medium", "advanced")
        and rec.get("profile", "basic") == meta["profile"]
        and all(rec[k] == meta[k] for k in ("task", "seed", "model")),
        "parent identity mismatch",
    )
    with np.load(parent / "steps.npz", allow_pickle=False) as p:
        require(
            np.allclose(p["state"][cut], first_state, rtol=0, atol=1e-7)
            and np.array_equal(p["action"][:cut], applied[1 : cut + 1]),
            "parent prefix mismatch",
        )
    for cam in CAMS:
        images = raw[cam]
        require(images.dtype == np.uint8 and images.shape == (n, 256, 256, 3), cam + " format")
        reference = np.load(parent / (cam + ".npy"), mmap_mode="r", allow_pickle=False)[cut]
        require(np.abs(reference.astype(float) - images[0]).mean() < 1, cam + " takeover image")
    return rec, raw, applied[1:, 7]


def export(branch: Path, dest: Path) -> dict:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    branch, dest = Path(branch).resolve(strict=True), Path(dest).resolve()
    require(not dest.exists() and branch not in dest.parents, "fresh separate dataset required")
    rec, raw, _ = raw_data(branch)
    features = {
        k: dict(dtype="float32", shape=(8,), names=[f"joint_{i}" for i in range(8)])
        for k in ("observation.state", "action")
    }
    features.update(
        {
            k: dict(dtype="video", shape=(256, 256, 3), names=["height", "width", "channels"])
            for k in IMAGES.values()
        }
    )
    writer = LeRobotDataset.create(
        dest.name,
        root=dest,
        fps=20,
        features=features,
        vcodec="h264",
        encoder_threads=2,
        video_backend="pyav",
    )
    try:
        for i in range(rec["L"]):
            writer.add_frame(
                {
                    "observation.state": raw["state"][i],
                    "action": raw["action"][i],
                    "task": TASK,
                    **{k: raw[c][i].copy() for c, k in IMAGES.items()},
                }
            )
        writer.save_episode(parallel_encoding=False)
    finally:
        writer.finalize()
    return check(branch, dest)


def open_dataset(roots, old_count=0):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.datasets.factory import resolve_delta_timestamps
    from ..course_train import _CumulativeDataset
    from ..training_view import parent_stats_from_checkpoint
    import numpy as np

    policy = PreTrainedConfig.from_pretrained(str(PARENT))
    require(
        isinstance(policy, SmolVLAConfig) and list(policy.action_delta_indices) == list(range(50)),
        "parent action offsets",
    )
    stats = parent_stats_from_checkpoint(PARENT)
    for entry in stats.values():
        require(
            all(len(v) == 8 and np.isfinite(v).all() for v in entry.values()) and min(entry["std"]) >= 0,
            "parent statistics",
        )
    datasets = []
    for root in roots:
        root = Path(root).resolve(strict=True)
        info = read(root / "meta/info.json")
        require(
            info["fps"] == 20
            and info["codebase_version"].startswith("v3.")
            and all(
                (root / p).exists()
                for p in ("data", "videos", "meta/tasks.parquet", "meta/stats.json", "meta/episodes")
            ),
            "LeRobot v3 dataset",
        )
        meta = LeRobotDatasetMetadata(root.name, root=root)
        datasets.append(
            LeRobotDataset(
                root.name,
                root=root,
                video_backend="pyav",
                tolerance_s=1e-4,
                delta_timestamps=resolve_delta_timestamps(policy, meta),
            )
        )
    stages = ["043691"] * old_count + ["S4"] * (len(roots) - old_count)
    return _CumulativeDataset(
        datasets,
        stages,
        stats,
        required_features=set(policy.input_features) | set(policy.output_features),
    )


def probe(ds, indices):
    import torch

    loader = torch.utils.data.DataLoader(
        ds,
        batch_sampler=[indices],
        num_workers=0,
        generator=torch.Generator().manual_seed(SEED + 7000003),
    )
    batch = next(iter(loader))
    expected = {
        "action": (50, 8),
        "observation.state": (1, 8),
        **{k: (3, 256, 256) for k in IMAGES.values()},
    }
    for key, shape in expected.items():
        a = batch[key]
        require(
            tuple(a.shape) == (len(indices), *shape)
            and a.device.type == "cpu"
            and a.dtype == torch.float32
            and a.isfinite().all(),
            f"bad tensor {key}",
        )
    require(
        all(not torch.is_tensor(v) or v.device.type == "cpu" for v in batch.values())
        and tuple(batch["action_is_pad"].shape) == (len(indices), 50)
        and not any(v.any() for k, v in batch.items() if k.endswith("_is_pad")),
        "padding or device",
    )
    return batch, {k: list(batch[k].shape) for k in expected}


def check(branch: Path, dataset: Path) -> dict:
    """Re-open existing data without rewriting a view, including legacy loadview paths."""
    import av
    import numpy as np
    import pyarrow.parquet as pq

    branch, root = Path(branch).resolve(strict=True), Path(dataset).resolve(strict=True)
    rec, raw, _ = raw_data(branch)
    n = rec["L"]
    table = pq.read_table(root / "data")
    for key, expected in [
        ("index", np.arange(n)),
        ("frame_index", np.arange(n)),
        ("episode_index", np.zeros(n)),
        ("task_index", np.zeros(n)),
        ("observation.state", raw["state"]),
        ("action", raw["action"]),
    ]:
        require(np.array_equal(table[key].to_pylist(), expected), "Parquet " + key)
    require(
        np.allclose(table["timestamp"].to_numpy(), np.arange(n) / 20, atol=1e-5, rtol=0), "timestamp"
    )
    ds = open_dataset([root])
    require(len(ds) == n and ds.num_episodes == 1, "episode count")
    starts = sorted({0, (n - 50) // 2, n - 50})
    batch, shapes = probe(ds, starts)
    require(
        batch["index"].tolist() == batch["frame_index"].tolist() == starts
        and batch["task"] == [TASK] * len(starts),
        "task or index",
    )
    for j, i in enumerate(starts):
        require(
            np.array_equal(batch["action"][j].numpy(), raw["action"][i : i + 50])
            and np.array_equal(batch["observation.state"][j, 0].numpy(), raw["state"][i]),
            "DataLoader state/action mismatch",
        )
    errors = {}
    for cam, key in IMAGES.items():
        path = root / ds.datasets[0].meta.get_video_file_path(0, key)
        errors[cam] = {}
        with av.open(str(path)) as stream:
            video = stream.streams.video[0]
            require(
                (video.width, video.height, video.average_rate, video.codec_context.name)
                == (256, 256, 20, "h264"),
                cam + " stream",
            )
            count = 0
            for i, frame in enumerate(stream.decode(video=0)):
                count += 1
                require(abs(frame.time - i / 20) < 1e-5, cam + " time")
                rgb = frame.to_ndarray(format="rgb24").astype(np.float32)
                require(i < n and np.abs(rgb - raw[cam][i]).mean() < 12, cam + ' raw RGB alignment')
                if i in starts:
                    observed = batch[key][starts.index(i)].permute(1, 2, 0).numpy()
                    require(np.array_equal(rgb / 255, observed), cam + " decoder mismatch")
                    errors[cam][str(i)] = float(np.abs(rgb - raw[cam][i]).mean())
            require(count == n and max(errors[cam].values()) < 12, cam + " length or RGB mismatch")
    return dict(
        ok=True,
        branch_path=str(branch),
        dataset_path=str(root),
        frames=n,
        legal_starts=n - 49,
        probe_starts=starts,
        padding=False,
        rgb_mae_uint8=errors,
        fps=20,
        instruction=TASK,
        shapes=shapes,
        parent_checkpoint=str(PARENT),
        device="cpu",
        decoded_frames_per_camera=n,
        training_started=False,
    )
