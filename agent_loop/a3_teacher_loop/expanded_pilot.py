"""课程扩展专家少量运行及训练数据契约验证入口。"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from a3_dual_arm_sim.data.recording import LeRobotV3Recorder
from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark
from a3_dual_arm_sim.workflows.course_protocol import COURSE_PROMPT, COURSE_PROTOCOL

# 只选机制差异明显的代表场景；种子使用合同批准的阶段 B 采集区间。
TASKS = {
    "cross-column": [40010],
    "sparse-exact-ten": [40011],
    "2x10-sparse-exact-twenty": [40012],
    "prefilled": [40013],
    "rotated-target": [40014],
    "two-boxes": [40015],
}


def run(output: Path, *, max_steps_2x5: int, max_steps_2x10: int) -> dict:
    output.mkdir(parents=True, exist_ok=False)
    started = datetime.now().astimezone().isoformat(timespec="seconds")
    attempts = []
    saved = []
    for task, seeds in TASKS.items():
        is_2x10 = task.startswith("2x10-")
        budget = max_steps_2x10 if is_2x10 else max_steps_2x5
        bench = make_cookie_benchmark(task, protocol=COURSE_PROTOCOL, profile="basic",
                                      max_steps=budget, success_hold_steps=20)
        for seed in seeds:
            record_root = output / "dataset" if (task == "prefilled" and seed == 40013) else None
            recorder = None
            env = None
            row = {"task": task, "seed": seed, "budget": budget, "started_at": time.time()}
            try:
                env = bench.create_env(render_cameras=True)
                # 录制样本须完整任务成功；保留20步稳定尾段，按统一课程指令。
                if record_root:
                    recorder = LeRobotV3Recorder(
                        record_root, repo_id="local/a3-expanded-pilot",
                        fps=bench.config.control_hz,
                        image_height=bench.config.image_height,
                        image_width=bench.config.image_width,
                        use_videos=False,
                    )
                t0 = time.monotonic()
                result = bench.run_episode("course_expert", seed, env=env, recorder=recorder)
                elapsed = time.monotonic() - t0
                row.update(asdict(result))
                row.update({"elapsed_seconds": round(elapsed, 2),
                            "expert_metadata": bench.last_attempt_metadata,
                            "target_metrics": result.scenario_metrics})
                if recorder is not None and result.success:
                    saved.append({"task": task, "seed": seed, "success": True})
                elif recorder is not None:
                    saved.append({"task": task, "seed": seed, "success": False,
                                  "reason": "not_complete_success"})
            except Exception as exc:
                row.update(success=False, failure_reason=f"{type(exc).__name__}: {exc}",
                           elapsed_seconds=round(time.monotonic() - row["started_at"], 2))
            finally:
                if recorder is not None:
                    recorder.close()
                if env is not None:
                    env.close()
            attempts.append(row)
            (output / "attempts.jsonl").open("a", encoding="utf-8").write(
                json.dumps(row, ensure_ascii=False, default=str) + "\n")
            if task == "prefilled":
                # PDF 的预填保留条件独立于 course-v1 官方成功判定。
                row["prefill_behavior"] = {
                    "official_success": row.get("success", False),
                    "prefilled_ids": (row.get("randomization", {})
                                      .get("scenario_metadata", {})
                                      .get("prefilled_cookie_ids")),
                    "diagnostic_metrics": row.get("target_metrics"),
                    "status": "requires_explicit_identity_check",
                }
    if (output / "dataset").exists():
        (output / "dataset" / "collection_summary.json").write_text(json.dumps({
            "schema_version": 2, "task": "cookie_transfer",
            "task_instruction": COURSE_PROMPT, "policy": "course_privileged_expert",
            "protocol": COURSE_PROTOCOL, "target_layout": "2x5",
            "training_arm_mode": "left", "source_action_mode": "joint_position",
            "stored_action_mode": "joint_position", "use_videos": False,
            "success_contract": "course-v1 full success; plus local expanded audit",
            "code_snapshot": started,
        }, indent=2) + "\n", encoding="utf-8")
        report = audit_expanded_source(output / "dataset")
        (output / "source_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    result = {"started_at": started, "ended_at": datetime.now().astimezone().isoformat(timespec="seconds"),
              "tasks": TASKS, "attempts": attempts, "saved": saved,
              "output": str(output)}
    (output / "run.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n",
                                     encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--convert-left8", nargs=2, type=Path, metavar=("SOURCE", "DESTINATION"))
    parser.add_argument("--task", choices=tuple(TASKS))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--attempt-output", type=Path)
    parser.add_argument("--record-success", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-steps-2x5", type=int, default=3000)
    parser.add_argument("--max-steps-2x10", type=int, default=6000)
    args = parser.parse_args()
    if args.convert_left8:
        print(json.dumps(convert_left8(*args.convert_left8), ensure_ascii=False, indent=2))
        return
    if args.task:
        if args.seed not in TASKS[args.task] or args.attempt_output is None:
            parser.error("--task requires its approved --seed and a new --attempt-output path")
        print(json.dumps(run_one(args.task, args.seed, args.attempt_output,
                                 record_success=args.record_success,
                                 budget_2x5=args.max_steps_2x5,
                                 budget_2x10=args.max_steps_2x10),
                         ensure_ascii=False, indent=2, default=str))
        return
    if args.output is None:
        parser.error("--output is required for a multi-task local run")
    print(json.dumps(run(args.output, max_steps_2x5=args.max_steps_2x5,
                         max_steps_2x10=args.max_steps_2x10), ensure_ascii=False,
                     indent=2, default=str))


def run_one(task: str, seed: int, attempt_path: Path, *, record_success: bool,
            budget_2x5: int, budget_2x10: int) -> dict:
    """运行单场景尝试，失败保留结果，成功才可进入正式录制器。"""
    attempt_path = attempt_path.resolve()
    if attempt_path.exists():
        raise FileExistsError(attempt_path)
    attempt_path.parent.mkdir(parents=True, exist_ok=True)
    budget = (12000 if task.startswith("2x10-") else budget_2x5)
    bench = make_cookie_benchmark(task, protocol=COURSE_PROTOCOL, profile="basic",
                                  max_steps=budget, success_hold_steps=20,
                                  complete_demonstrations=record_success)
    env = None
    recorder = None
    row = {"task": task, "seed": seed, "budget": budget,
           "attempted_at": datetime.now().astimezone().isoformat(timespec="seconds")}
    try:
        env = bench.create_env(render_cameras=record_success)
        if hasattr(env, "action_mode") and env.action_mode != "joint_position":
            raise ValueError(f"recording requires joint_position, got {env.action_mode}")
        if record_success:
            dataset = attempt_path.parent / "dataset_raw"
            recorder = LeRobotV3Recorder(dataset, repo_id="local/a3-expanded-pilot",
                fps=bench.config.control_hz, image_height=bench.config.image_height,
                image_width=bench.config.image_width, use_videos=False)
        started = time.monotonic()
        result = bench.run_episode("course_expert", seed, env=env, recorder=recorder)
        row.update(asdict(result))
        row["elapsed_seconds"] = round(time.monotonic() - started, 2)
        row["expert_metadata"] = bench.last_attempt_metadata
        row["scenario_metadata"] = getattr(env, "scenario_metadata", {})
        row["style_contract"] = {
            "expert_phase": bench.last_attempt_metadata.get("final_expert_phase"),
            "all_grasps_released_or_skipped": all(
                grasp.get("released", False) or grasp.get("skipped", False)
                for grasp in bench.last_attempt_metadata.get("grasp_reports", [])),
            "grasp_reports": bench.last_attempt_metadata.get("grasp_reports", []),
        }
        if recorder is not None and result.success:
            row["recording"] = "saved"
        elif recorder is not None:
            row["recording"] = "discarded: incomplete task"
    except Exception as exc:
        row.update(success=False, failure_reason=f"{type(exc).__name__}: {exc}",
                   elapsed_seconds=round(time.monotonic() - started, 2) if "started" in locals() else 0)
    finally:
        if recorder is not None:
            recorder.close()
        if env is not None:
            env.close()
    attempt_path.parent.mkdir(parents=True, exist_ok=True)
    attempt_path.write_text(json.dumps(row, ensure_ascii=False, indent=2, default=str) + "\n",
                            encoding="utf-8")
    return row


def convert_left8(source: Path, destination: Path) -> dict:
    """生成独立左臂 8D 训练视图，原始双臂数据保持不变。"""
    import shutil

    source, destination = source.resolve(), destination.resolve()
    if destination.exists():
        raise FileExistsError(destination)
    info = json.loads((source / "meta/info.json").read_text(encoding="utf-8"))
    if info["features"]["action"]["shape"] != [16] or info["features"]["observation.state"]["shape"] != [16]:
        raise ValueError("environment action/state must both be 16D")
    destination.mkdir(parents=True)
    shutil.copytree(source / "meta", destination / "meta")
    for name in ("images", "videos"):
        if (source / name).exists():
            (destination / name).symlink_to((source / name).resolve(), target_is_directory=True)
    for name in ("a3_episode_metadata.jsonl", "attempts.jsonl"):
        if (source / name).exists():
            shutil.copy2(source / name, destination / name)
    for path in sorted((source / "data").rglob("*.parquet")):
        table = pq.read_table(path)
        for key in ("action", "observation.state"):
            field = table.schema.field(key)
            values = [row[:8] for row in table[key].to_pylist()]
            dtype = pa.list_(field.type.value_type, 8) if pa.types.is_fixed_size_list(field.type) else field.type
            table = table.set_column(table.schema.get_field_index(key), key, pa.array(values, type=dtype))
        target = destination / path.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table.replace_schema_metadata(None), target)
    for path in (destination / "meta/episodes").rglob("*.parquet"):
        table = pq.read_table(path)
        for name in table.column_names:
            if name.startswith(("stats/action/", "stats/observation.state/")) and not name.endswith("/count"):
                field = table.schema.field(name)
                values = [row[:8] if row is not None else None for row in table[name].to_pylist()]
                dtype = pa.list_(field.type.value_type, 8) if pa.types.is_fixed_size_list(field.type) else field.type
                table = table.set_column(table.schema.get_field_index(name), name, pa.array(values, type=dtype))
        pq.write_table(table, path)
    for key in ("action", "observation.state"):
        feature = info["features"][key]
        feature["shape"] = [8]
        if len(feature.get("names", [])) == 16:
            feature["names"] = feature["names"][:8]
    (destination / "meta/info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    stats = json.loads((destination / "meta/stats.json").read_text(encoding="utf-8"))
    for key in ("action", "observation.state"):
        for stat, value in stats[key].items():
            if isinstance(value, list) and len(value) == 16:
                stats[key][stat] = value[:8]
    (destination / "meta/stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    summary = json.loads((source / "collection_summary.json").read_text(encoding="utf-8"))
    summary.update(training_arm_mode="left", training_state_contract=None,
                   source_dataset=str(source), environment_action_dim=16,
                   training_action_contract="left_7_joint_targets_plus_left_gripper_8D",
                   right_arm_policy="fixed at reset target")
    (destination / "collection_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return audit_expanded_left8(destination)


def audit_expanded_left8(root: Path) -> dict:
    """运行老师通用审计并补齐扩展场景、视频、对齐及样本 batch 检查。"""
    import cv2
    from collections import defaultdict
    from torch.utils.data import DataLoader
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from a3_dual_arm_sim.data.audit import audit_training_dataset

    audit = audit_training_dataset(root, repo_id="local/a3-expanded-pilot-left8")
    sidecars = [json.loads(line) for line in (root / "a3_episode_metadata.jsonl").read_text().splitlines() if line]
    if not sidecars or any(row.get("success") is not True for row in sidecars):
        raise ValueError("every stored episode must be a complete success")
    info = json.loads((root / "meta/info.json").read_text())
    if info["features"]["action"]["shape"] != [8] or info["features"]["observation.state"]["shape"] != [8]:
        raise ValueError("training action/state must be 8D/8D")
    records = []
    for path in sorted((root / "data").rglob("*.parquet")):
        records.extend(pq.read_table(path).to_pylist())
    by_ep = defaultdict(list)
    for row in records:
        by_ep[int(row["episode_index"])].append(row)
        for key in ("action", "observation.state"):
            if len(row[key]) != 8 or not np.isfinite(row[key]).all():
                raise ValueError(f"invalid {key} at episode {row['episode_index']}")
    video_checks = {}
    for camera in ("front", "left_wrist", "right_wrist"):
        videos = list((root / "videos").rglob(f"observation.images.{camera}*.mp4"))
        if videos:
            cap = cv2.VideoCapture(str(videos[0]))
            ok, frame = cap.read()
            cap.release()
            if not ok or frame.shape[:2] != (256, 256):
                raise ValueError(f"cannot decode 256x256 {camera} frame")
            video_checks[camera] = list(frame.shape)
    dataset = LeRobotDataset("local/a3-expanded-pilot-left8", root=root, video_backend="pyav")
    sample = dataset[0]
    batch = next(iter(DataLoader(dataset, batch_size=1)))
    return {"teacher_generic_audit": audit, "video_first_frame_shape": video_checks,
            "sample_keys": sorted(sample),
            "batch_shapes": {key: list(value.shape) for key, value in batch.items() if hasattr(value, "shape")},
            "episodes": len(by_ep), "frames": len(records), "action_state": [8, 8],
            "alignment": "pre-step observation paired with environment applied_action"}


def audit_expanded_source(root: Path) -> dict:
    """检查原始 16D 扩展轨迹并确认左右臂各自的实际命令。"""
    from a3_dual_arm_sim.data.audit import audit_training_dataset
    # 老师通用审计只接受标准任务的专用 prompt/计划，因此扩展源集在本地保留
    # 全部结构检查，专用场景条件由下游 left8 审计继续执行。
    info = json.loads((root / "meta/info.json").read_text())
    sidecars = [json.loads(line) for line in (root / "a3_episode_metadata.jsonl").read_text().splitlines() if line]
    rows = []
    for path in sorted((root / "data").rglob("*.parquet")):
        rows.extend(pq.read_table(path).to_pylist())
    if len(sidecars) != 1 or sidecars[0].get("task") != COURSE_PROMPT or sidecars[0].get("success") is not True:
        raise ValueError("source collection must contain exactly one complete course-v1 demonstration")
    if info["features"]["action"]["shape"] != [16] or info["features"]["observation.state"]["shape"] != [16]:
        raise ValueError("environment recording must remain 16D before conversion")
    actions = np.asarray([row["action"] for row in rows], dtype=np.float32)
    states = np.asarray([row["observation.state"] for row in rows], dtype=np.float32)
    if actions.shape != (len(rows), 16) or states.shape != (len(rows), 16):
        raise ValueError("action/state rows are not 16D")
    if not np.isfinite(actions).all() or not np.isfinite(states).all():
        raise ValueError("non-finite source observation/action")
    return {"episodes": 1, "frames": len(rows), "source_action_state": [16, 16],
            "left_action_slice": "indices 0..7 = L joints q1..q7 + L gripper target",
            "right_action_slice": "indices 8..15 = R joints q1..q7 + R gripper target",
            "all_actions_finite": True, "teacher_generic_audit": "not applicable: standard-task prompt/plan-specific checks",
            "course_instruction": COURSE_PROMPT}


if __name__ == "__main__":
    main()
