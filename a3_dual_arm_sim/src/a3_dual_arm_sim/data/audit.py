from __future__ import annotations

import json
from pathlib import Path
from typing import Any

CAMERA_KEYS = (
    "observation.images.front",
    "observation.images.left_wrist",
    "observation.images.right_wrist",
)


def _audit_teleop_episodes(episodes: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    """Validate human demonstrations against their recorded task completion."""
    layout = summary.get("target_layout")
    required = {"2x5": 10, "2x10": 20}.get(layout)
    hold = summary.get("required_success_hold_steps", 0)
    if required is None or hold < 1 or not summary.get("task_instruction"):
        raise ValueError("Teleop dataset is missing its task completion settings")
    for episode in episodes:
        metadata = episode.get("randomization", {})
        if (
            episode.get("controller_type") != "human_teleop"
            or episode.get("stored_action_mode") != "joint_position"
            or episode.get("task") != summary["task_instruction"]
            or metadata.get("target_layout") != layout
            or metadata.get("cookies_in_target") != required
            or metadata.get("cookies_in_source") != 80 - required
            or metadata.get("success_hold_count", 0) < hold
            or metadata.get("safety_reason")
            or metadata.get("recorded_right_view") != summary.get("recorded_right_view")
        ):
            raise ValueError("Teleop episode does not match its recorded completion contract")
        if layout == "2x10" and metadata.get("target_column_counts") != [10, 10]:
            raise ValueError("2x10 teleop requires ten released cookies in each column")
        if layout == "2x5":
            slots = metadata.get("target_slot_occupancy", [])
            if (
                len(slots) != 10
                or -1 in slots
                or len(set(slots)) != 10
                or not metadata.get("target_touches_all_walls")
            ):
                raise ValueError("2x5 teleop requires ten occupied slots and complete box fill")


def audit_training_dataset(root: Path, *, repo_id: str) -> dict[str, Any]:
    """Fail fast on the parts of the LeRobot v3 contract used by A3 learned policies."""
    root = root.expanduser().resolve()
    info_path = root / "meta" / "info.json"
    metadata_path = root / "a3_episode_metadata.jsonl"
    collection_summary_path = root / "collection_summary.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"Missing LeRobot metadata: {info_path}")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Missing A3 episode metadata: {metadata_path}")
    if not collection_summary_path.is_file():
        raise FileNotFoundError(f"Missing grasp collection summary: {collection_summary_path}")

    info = json.loads(info_path.read_text(encoding="utf-8"))
    collection_summary = json.loads(collection_summary_path.read_text(encoding="utf-8"))
    if collection_summary.get("schema_version", 0) < 2:
        raise ValueError(
            "Dataset uses the obsolete transient-lift success contract; recollect it with the "
            "current stable-grasp expert"
        )
    if collection_summary.get("task") not in {"a3_grasp", "cookie_transfer"}:
        raise ValueError("Unsupported A3 training task")
    if (
        collection_summary.get("task") == "cookie_transfer"
        and collection_summary.get("stored_action_mode") != "joint_position"
    ):
        raise ValueError("Cookie training datasets require joint_position actions")
    if info.get("codebase_version") != "v3.0":
        raise ValueError("A3 policy training requires a LeRobot v3.0 dataset")
    features = info.get("features", {})
    arm_mode = collection_summary.get("training_arm_mode", "dual")
    if arm_mode not in {"dual", "left"}:
        raise ValueError("Unsupported training_arm_mode")
    if arm_mode == "left" and collection_summary.get("task") != "cookie_transfer":
        raise ValueError("Left-only training is restricted to cookie_transfer")
    action_dim = 8 if arm_mode == "left" else 16
    expected_shapes = {
        **{key: [256, 256, 3] for key in CAMERA_KEYS},
        "observation.state": [action_dim],
        "action": [action_dim],
    }
    for key, shape in expected_shapes.items():
        actual = features.get(key, {}).get("shape")
        if actual != shape:
            raise ValueError(f"Feature {key!r} has shape {actual}, expected {shape}")

    # The summary records the storage format the collection *intended*.  LeRobot
    # decides the format from the declared feature dtype, and the two can drift
    # apart -- a recorder that passes `use_videos` without threading it into
    # `lerobot_features` writes PNG frames inline while the summary claims video.
    # The cost is about ten times the disk, which is worth catching here rather
    # than when a disk fills at episode 900.
    if "use_videos" in collection_summary:
        declared = {features.get(key, {}).get("dtype") for key in CAMERA_KEYS}
        expected_dtype = "video" if collection_summary["use_videos"] else "image"
        if declared != {expected_dtype}:
            raise ValueError(
                f"Collection summary says use_videos={collection_summary['use_videos']} "
                f"but the dataset declares camera dtypes {sorted(declared)}; "
                f"expected {{{expected_dtype!r}}}"
            )

    episodes = [
        json.loads(line)
        for line in metadata_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    is_teleop = collection_summary.get("policy") == "human_teleop"
    if not episodes or not all(item.get("success") is True for item in episodes):
        if is_teleop:
            raise ValueError("Teleop training requires complete successful demonstrations")
        raise ValueError("Training dataset must contain at least one successful expert episode")
    if info.get("total_episodes") != len(episodes):
        raise ValueError("LeRobot and A3 episode metadata counts do not match")

    if is_teleop:
        _audit_teleop_episodes(episodes, collection_summary)
    elif collection_summary.get("target_layout") == "2x10":
        from a3_dual_arm_sim.tasks.cookie_2x10_plan import Cookie2x10Plan

        for episode in episodes:
            metadata = episode.get("randomization", {})
            plan = Cookie2x10Plan.from_seed(collection_summary["first_grasp_mode"], episode["seed"])
            if (
                metadata.get("grasp_counts") != list(plan.batch_sizes)
                or metadata.get("first_grasp_count") != plan.first_grasp
                or metadata.get("cookies_in_target") != 20
                or metadata.get("cookies_in_source") != 60
                or metadata.get("target_column_counts") != [10, 10]
                or episode.get("task") != plan.prompt(metadata.get("source_column"))
            ):
                raise ValueError("2x10 episode counts or task instruction disagree with its plan")
            reports = metadata.get("grasp_reports", [])
            if len(reports) != 4 or any(
                report.get("planned_count") != planned
                or report.get("lifted") != planned
                or len(report.get("cookies", [])) != planned
                or not report.get("released")
                for report, planned in zip(reports, plan.batch_sizes, strict=True)
            ):
                raise ValueError(
                    "2x10 dataset requires four confirmed grasp reports, including zero skips"
                )
            transferred = [cookie for report in reports for cookie in report["cookies"]]
            if len(set(transferred)) != 20:
                raise ValueError("2x10 grasp reports must describe twenty distinct cookies")

    return {
        "root": str(root),
        "repo_id": repo_id,
        "episodes": len(episodes),
        "frames": int(info["total_frames"]),
        "tasks": int(info["total_tasks"]),
        "camera_keys": list(CAMERA_KEYS),
        "state_dim": action_dim,
        "action_dim": action_dim,
    }
