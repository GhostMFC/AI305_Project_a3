"""独立 heldout 采集、种子预检和 16D -> left8 转换。"""

from __future__ import annotations

import argparse
from dataclasses import asdict, is_dataclass, replace
import json
import math
from pathlib import Path
import shutil
from zoneinfo import ZoneInfo
from datetime import datetime


INSTRUCTION = "Fill the target box."
CAMERAS = tuple("observation.images." + name for name in ("front", "left_wrist", "right_wrist"))
SUCCESS_COUNT = 5
MIN_FRAMES = 50
SEED_WINDOWS = {"2x5": (210000, 210099), "2x10": (210100, 210199)}


def beijing_timestamp() -> str:
    """日志和配置只使用北京时间的紧凑时间标识。"""
    return datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S")


def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def scan_used_seeds(datasets_root: Path) -> dict[int, list[str]]:
    """递归读取所有 A3 sidecar，返回种子及其来源，不修改任何数据。"""
    root = Path(datasets_root).resolve(strict=True)
    used: dict[int, list[str]] = {}
    for path in sorted(root.rglob("a3_episode_metadata.jsonl")):
        for row in _read_jsonl(path):
            seed = row.get("seed")
            if type(seed) is not int or seed < 0:
                raise ValueError(f"非法 seed: {path}")
            used.setdefault(seed, []).append(str(path))
    return used


def precheck_seed_window(datasets_root: Path, seed_start: int, count: int) -> dict:
    """检查候选窗口与全库、训练段、排除种子和正式评测段是否碰撞。"""
    from .contract import EXCLUDED_SEEDS, TRAINING_SEED_RANGES

    if type(seed_start) is not int or type(count) is not int or seed_start < 0 or count < 1:
        raise ValueError("seed_start/count 必须为非负起点和正整数长度")
    used = scan_used_seeds(datasets_root)
    collisions = []
    for seed in range(seed_start, seed_start + count):
        reasons = []
        if seed in used:
            reasons.append({"kind": "dataset", "paths": used[seed]})
        if any(lo <= seed <= hi for lo, hi in TRAINING_SEED_RANGES):
            reasons.append({"kind": "training_range"})
        if seed in EXCLUDED_SEEDS:
            reasons.append({"kind": "excluded_seed"})
        if 22000 <= seed <= 24999:
            reasons.append({"kind": "protected_eval_range"})
        if reasons:
            collisions.append({"seed": seed, "reasons": reasons})
    return {
        "checked_at": beijing_timestamp(),
        "datasets_root": str(Path(datasets_root).resolve()),
        "seed_start": seed_start,
        "seed_end": seed_start + count - 1,
        "count": count,
        "collision_count": len(collisions),
        "ok": not collisions,
        "collisions": collisions,
    }


class _DeferredRecorder:
    """延迟 benchmark 的保存决定，额外 heldout 门通过后才真正提交。"""

    def __init__(self, inner):
        self.inner = inner
        self.frames = 0
        self.active = False

    def start_episode(self, context, controller_type):
        if context.task != INSTRUCTION:
            try:
                context = replace(context, task=INSTRUCTION)
            except TypeError:
                # CPU 单测使用轻量 fake；正式接口的 EpisodeContext 是 dataclass。
                if not hasattr(context, "__dict__"):
                    raise ValueError(f"heldout 指令必须是 {INSTRUCTION!r}")
                values = dict(vars(context))
                values["task"] = INSTRUCTION
                context = type(context)(**values)
        self.frames = 0
        self.active = True
        self.inner.start_episode(context, controller_type)

    def add_frame(self, observation, action):
        self.inner.add_frame(observation, action)
        self.frames += 1

    def set_episode_metadata(self, metadata):
        if hasattr(self.inner, "set_episode_metadata"):
            self.inner.set_episode_metadata(metadata)

    def finish_episode(self, success=None):
        # benchmark 的结论先暂存；真正保存由 resolve() 的更严格条件决定。
        return None

    def discard_episode(self):
        # 同上，避免 benchmark 先清空后无法统一记录最终判定。
        return None

    def resolve(self, keep: bool):
        if not self.active:
            return
        if keep:
            self.inner.finish_episode(success=True)
        else:
            self.inner.discard_episode()
        self.active = False

    def abort(self):
        if self.active:
            self.inner.discard_episode()
            self.active = False


def _result_mapping(result) -> dict:
    if is_dataclass(result):
        return asdict(result)
    if isinstance(result, dict):
        return dict(result)
    return dict(vars(result))


def _safety_terminated(result) -> bool:
    failure = getattr(result, "failure_reason", None)
    if isinstance(failure, str) and "safety" in failure.lower():
        return True
    for value in (getattr(result, "randomization", None), getattr(result, "scenario_metrics", None)):
        if isinstance(value, dict) and value.get("safety_reason"):
            return True
    return False


def successful_attempt(task: str, result, frames: int) -> tuple[bool, list[str]]:
    """heldout 的保存门：完整成功、安全、分数和最小帧数缺一不可。"""
    required_score = 20 if task.startswith("2x10") else 10
    reasons = []
    if getattr(result, "success", None) is not True:
        reasons.append("result.success is not True")
    if _safety_terminated(result):
        reasons.append("safety termination")
    score = getattr(result, "score", None)
    if not isinstance(score, (int, float)) or not math.isfinite(score) or score < required_score:
        reasons.append(f"score < {required_score}")
    if type(frames) is not int or frames < MIN_FRAMES:
        reasons.append(f"frames < {MIN_FRAMES}")
    return not reasons, reasons


def _append_attempt(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def collect_task(task: str, seed_start: int, output: Path, *, seed_end: int | None = None,
                 success_count: int = SUCCESS_COUNT,
                  benchmark_factory=None, recorder_factory=None) -> dict:
    """从 seed_start 顺序尝试，直到恰好保存指定数量的成功轨迹。"""
    if task not in ("2x5", "2x10"):
        raise ValueError("heldout 仅支持 2x5 或 2x10")
    if type(seed_start) is not int or seed_start < 0:
        raise ValueError("seed_start 必须是非负整数")
    if seed_end is None:
        seed_end = seed_start + 99
    if type(seed_end) is not int or seed_end < seed_start:
        raise ValueError("seed_end 必须不小于 seed_start")
    if success_count != SUCCESS_COUNT:
        raise ValueError(f"正式 heldout 必须恰好收集 {SUCCESS_COUNT} 条成功轨迹")
    if benchmark_factory is None:
        from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark
        benchmark_factory = make_cookie_benchmark
    if recorder_factory is None:
        from a3_dual_arm_sim.data.recording import LeRobotV3Recorder
        recorder_factory = LeRobotV3Recorder

    root = Path(output).resolve()
    if root.exists():
        raise FileExistsError(root)
    root.mkdir(parents=True)
    budget = 12000 if task.startswith("2x10") else 6000
    bench = benchmark_factory(task=task, protocol="course-v1", profile="basic",
                              max_steps=budget, success_hold_steps=20)
    recorder = recorder_factory(root, repo_id=f"local/{root.name}", fps=bench.config.control_hz,
                                image_height=bench.config.image_height,
                                image_width=bench.config.image_width, use_videos=True)
    attempts_path = root / "attempts.jsonl"
    saved, seed = 0, seed_start
    try:
        # 窗口用完就停止，不能借用相邻任务或未预检的种子。
        while saved < success_count and seed <= seed_end:
            env = None
            gate = _DeferredRecorder(recorder)
            row = {"attempted_at": beijing_timestamp(), "task": task, "seed": seed,
                   "budget": budget, "instruction": INSTRUCTION}
            try:
                env = bench.create_env(render_cameras=True)
                result = bench.run_episode("expert", seed, env=env, recorder=gate)
                keep, reasons = successful_attempt(task, result, gate.frames)
                gate.resolve(keep)
                row.update(_result_mapping(result))
                row.update({"frames": gate.frames, "saved": keep, "rejection_reasons": reasons})
                if keep:
                    saved += 1
                    row["episode_index"] = saved - 1
            except BaseException as exc:
                # 录制异常不是普通任务失败；记录后停止，避免反复提交损坏的缓冲区。
                gate.abort()
                row.update({"success": False, "saved": False,
                            "rejection_reasons": [f"{type(exc).__name__}: {exc}"]})
                _append_attempt(attempts_path, row)
                raise
            finally:
                if env is not None:
                    env.close()
            _append_attempt(attempts_path, row)
            seed += 1
    finally:
        recorder.close()

    if saved != success_count:
        raise RuntimeError(f"种子窗口已用完，只保存了 {saved}/{success_count} 集")
    sidecars = _read_jsonl(root / "a3_episode_metadata.jsonl")
    indices = [row.get("episode_index") for row in sidecars]
    if len(sidecars) != success_count or indices != list(range(success_count)):
        raise ValueError("heldout sidecar 必须恰好包含连续 episode_index 0..4")
    summary = {"task": task, "profile": "basic", "protocol": "course-v1",
               "instruction": INSTRUCTION, "seed_start": seed_start, "seed_end": seed_end,
               "next_seed": seed,
               "successes": saved, "attempts": seed - seed_start, "fps": bench.config.control_hz,
               "use_videos": True, "max_steps": budget, "success_hold_steps": 20,
               "output": str(root), "created_at": beijing_timestamp()}
    (root / "collection_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def _slice_list_column(table, key: str, width: int):
    import pyarrow as pa

    index = table.schema.get_field_index(key)
    if index < 0:
        raise ValueError(f"缺少列: {key}")
    field = table.schema.field(key)
    values = table[key].to_pylist()
    if any(row is None or len(row) < width for row in values):
        raise ValueError(f"{key} 维度不足")
    sliced = [row[:width] for row in values]
    dtype = pa.list_(field.type.value_type, width) if pa.types.is_fixed_size_list(field.type) else field.type
    return table.set_column(index, key, pa.array(sliced, type=dtype))


def _slice_16_arrays(value):
    """递归裁剪 stats JSON 中恰好 16 长的数值数组。"""
    if isinstance(value, dict):
        return {key: _slice_16_arrays(item) for key, item in value.items()}
    if isinstance(value, list):
        if len(value) == 16 and all(isinstance(item, (int, float)) for item in value):
            return value[:8]
        return [_slice_16_arrays(item) for item in value]
    return value


def _episode_rows(root: Path) -> list[dict]:
    import pyarrow.parquet as pq

    rows = []
    for path in sorted((root / "meta" / "episodes").rglob("*.parquet")):
        rows.extend(pq.read_table(path).to_pylist())
    return sorted(rows, key=lambda row: int(row["episode_index"]))


def audit_left8(root: Path) -> dict:
    """纯 CPU 审计 left8 的数值、元数据、视频和 episode 对齐。"""
    import numpy as np
    import pyarrow.parquet as pq

    root = Path(root).resolve(strict=True)
    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    features = info["features"]
    if info.get("fps") != 20:
        raise ValueError("left8 fps 必须为 20")
    for key in ("action", "observation.state"):
        if features.get(key, {}).get("shape") != [8]:
            raise ValueError(f"{key} shape 必须为 [8]")
    for camera in CAMERAS:
        if features.get(camera, {}).get("dtype") != "video":
            raise ValueError(f"{camera} dtype 必须为 video")
        if not list((root / "videos" / camera).rglob("*.mp4")):
            raise ValueError(f"缺少 {camera} MP4")

    frames = 0
    for path in sorted((root / "data").rglob("*.parquet")):
        table = pq.read_table(path, columns=["action", "observation.state"])
        for key in ("action", "observation.state"):
            values = np.asarray(table[key].to_pylist(), dtype=np.float64)
            if values.ndim != 2 or values.shape[1] != 8 or not np.isfinite(values).all():
                raise ValueError(f"{path}: {key} 必须是有限 8D")
        frames += table.num_rows

    sidecars = _read_jsonl(root / "a3_episode_metadata.jsonl")
    episodes = _episode_rows(root)
    for episode in episodes:
        for name, value in episode.items():
            if (name.startswith(("stats/action/", "stats/observation.state/"))
                    and not name.endswith("/count") and value is not None
                    and isinstance(value, list) and len(value) != 8):
                raise ValueError(f"meta/episodes {name} 必须为 8D")
    expected = list(range(len(sidecars)))
    if [row.get("episode_index") for row in sidecars] != expected:
        raise ValueError("sidecar episode_index 不连续")
    if [int(row["episode_index"]) for row in episodes] != expected:
        raise ValueError("meta/episodes 与 sidecar episode_index 不对齐")
    if info.get("total_episodes") != len(sidecars):
        raise ValueError("info total_episodes 与 sidecar 不一致")
    return {"episodes": len(sidecars), "frames": frames, "action_state": [8, 8],
            "fps": 20, "cameras": list(CAMERAS)}


def convert_left8(source: Path, destination: Path | None = None, *, video_linker=None) -> dict:
    """复制 16D 数据集为独立 left8 训练副本，原目录保持不变。"""
    import pyarrow.parquet as pq

    source = Path(source).resolve(strict=True)
    destination = (Path(destination).resolve() if destination is not None
                   else source.with_name(source.name + "_left8"))
    if destination == source or destination.exists():
        raise FileExistsError(destination)
    info = json.loads((source / "meta" / "info.json").read_text(encoding="utf-8"))
    if (info.get("features", {}).get("action", {}).get("shape") != [16]
            or info.get("features", {}).get("observation.state", {}).get("shape") != [16]):
        raise ValueError("源数据 action/state 必须都是 16D")
    if info.get("fps") != 20:
        raise ValueError("源数据 fps 必须为 20")

    destination.mkdir(parents=True)
    try:
        shutil.copytree(source / "meta", destination / "meta")
        for name in ("a3_episode_metadata.jsonl", "attempts.jsonl", "collection_summary.json"):
            if (source / name).is_file():
                shutil.copy2(source / name, destination / name)
        if not (source / "videos").is_dir():
            raise ValueError("源数据缺少 videos 目录")
        if video_linker is None:
            # 正式转换必须共享原视频，避免复制大文件且绝不改写 16D 源目录。
            (destination / "videos").symlink_to((source / "videos").resolve(), target_is_directory=True)
        else:
            # 仅供无符号链接权限的纯 CPU 单测注入等价只读视图。
            video_linker(source / "videos", destination / "videos")

        for path in sorted((source / "data").rglob("*.parquet")):
            table = pq.read_table(path)
            table = _slice_list_column(table, "action", 8)
            table = _slice_list_column(table, "observation.state", 8)
            target = destination / path.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(table, target)

        for path in sorted((destination / "meta" / "episodes").rglob("*.parquet")):
            table = pq.read_table(path)
            for name in table.column_names:
                if name.startswith(("stats/action/", "stats/observation.state/")) and not name.endswith("/count"):
                    table = _slice_list_column(table, name, 8)
            pq.write_table(table, path)

        for key in ("action", "observation.state"):
            feature = info["features"][key]
            feature["shape"] = [8]
            names = feature.get("names")
            if isinstance(names, list) and len(names) == 16:
                feature["names"] = names[:8]
        (destination / "meta" / "info.json").write_text(
            json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        stats_path = destination / "meta" / "stats.json"
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        for key in ("action", "observation.state"):
            if key in stats:
                stats[key] = _slice_16_arrays(stats[key])
        stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        report = audit_left8(destination)
    except BaseException:
        shutil.rmtree(destination, ignore_errors=True)
        raise
    return {"source": str(source), "destination": str(destination), **report}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    collect = actions.add_parser("collect")
    collect.add_argument("--task", choices=("2x5", "2x10"), required=True)
    collect.add_argument("--seed-start", type=int, required=True)
    collect.add_argument("--output", type=Path, required=True)
    precheck = actions.add_parser("precheck-seeds")
    precheck.add_argument("--datasets-root", type=Path, required=True)
    precheck.add_argument("--seed-start", type=int, required=True)
    precheck.add_argument("--count", type=int, required=True)
    convert = actions.add_parser("convert-left8")
    convert.add_argument("source", type=Path)
    convert.add_argument("destination", type=Path, nargs="?")
    return parser


def main(argv=None):
    args = _parser().parse_args(argv)
    if args.action == "precheck-seeds":
        report = precheck_seed_window(args.datasets_root, args.seed_start, args.count)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if not report["ok"]:
            raise SystemExit(2)
        return
    if args.action == "convert-left8":
        print(json.dumps(convert_left8(args.source, args.destination), ensure_ascii=False, indent=2))
        return
    # 一次命令只采一个精确目录，避免不同任务的种子起点发生歧义。
    start, end = SEED_WINDOWS[args.task]
    if args.seed_start != start:
        raise SystemExit(f"{args.task} 必须从预检窗口起点 {start} 开始")
    report = collect_task(args.task, start, args.output, seed_end=end)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
