import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest import mock

from a3_teacher.heldout_collection import (
    INSTRUCTION,
    _DeferredRecorder,
    audit_left8,
    collect_task,
    convert_left8,
    precheck_seed_window,
    successful_attempt,
)

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError:
    pa = pq = None


class SeedPrecheckTests(unittest.TestCase):
    def test_detects_dataset_and_protected_collisions(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            nested = root / "datasets" / "old"
            nested.mkdir(parents=True)
            (nested / "a3_episode_metadata.jsonl").write_text(
                '{"seed": 26002}\n', encoding="utf-8")
            report = precheck_seed_window(root / "datasets", 26000, 5)
            self.assertFalse(report["ok"])
            self.assertEqual([row["seed"] for row in report["collisions"]], [26002])
            protected = precheck_seed_window(root / "datasets", 22000, 1)
            self.assertEqual(protected["collisions"][0]["reasons"][0]["kind"],
                             "protected_eval_range")


class SuccessGateTests(unittest.TestCase):
    def result(self, **changes):
        values = {"success": True, "score": 10, "failure_reason": None,
                  "randomization": {}, "scenario_metrics": {}}
        values.update(changes)
        return SimpleNamespace(**values)

    def test_success_requires_all_conditions(self):
        self.assertEqual(successful_attempt("2x5", self.result(), 50), (True, []))
        self.assertFalse(successful_attempt("2x10", self.result(score=19), 50)[0])
        self.assertFalse(successful_attempt("2x5", self.result(success=False), 50)[0])
        self.assertFalse(successful_attempt("2x5", self.result(), 49)[0])
        self.assertFalse(successful_attempt(
            "2x5", self.result(failure_reason="environment_safety_terminated"), 50)[0])

    def test_discard_does_not_increment_episode(self):
        class FakeRecorder:
            def __init__(self):
                self.episode = 0
                self.discards = 0

            def start_episode(self, context, controller_type):
                pass

            def add_frame(self, observation, action):
                pass

            def finish_episode(self, success=True):
                self.episode += 1

            def discard_episode(self):
                self.discards += 1

        recorder = FakeRecorder()
        gate = _DeferredRecorder(recorder)
        context = SimpleNamespace(task=INSTRUCTION)
        gate.start_episode(context, "fake")
        gate.discard_episode()
        gate.resolve(False)
        self.assertEqual((recorder.episode, recorder.discards), (0, 1))
        gate.start_episode(context, "fake")
        gate.finish_episode(True)
        gate.resolve(True)
        self.assertEqual(recorder.episode, 1)

    def test_collect_keeps_exactly_five_successes_and_uses_video_recorder(self):
        class FakeRecorder:
            created = None

            def __init__(self, root, **kwargs):
                self.root = Path(root)
                self.kwargs = kwargs
                self.episode = 0
                self.active_seed = None
                FakeRecorder.created = self

            def start_episode(self, context, controller_type):
                self.active_seed = context.seed

            def add_frame(self, observation, action):
                pass

            def set_episode_metadata(self, metadata):
                pass

            def finish_episode(self, success=True):
                with (self.root / "a3_episode_metadata.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps({"episode_index": self.episode,
                                             "seed": self.active_seed,
                                             "task": INSTRUCTION,
                                             "success": success}) + "\n")
                self.episode += 1

            def discard_episode(self):
                pass

            def close(self):
                pass

        class FakeEnv:
            def close(self):
                pass

        class FakeBench:
            def __init__(self):
                self.config = SimpleNamespace(control_hz=20, image_height=256, image_width=256)
                self.calls = []

            def create_env(self, render_cameras=False):
                self.assert_render = render_cameras
                return FakeEnv()

            def run_episode(self, policy, seed, env, recorder):
                context = SimpleNamespace(seed=seed, task="not-heldout", action_mode="joint_position")
                recorder.start_episode(context, "course_expert")
                for _ in range(50):
                    recorder.add_frame({}, [0.0] * 16)
                success = seed != 26000
                result = SimpleNamespace(success=success, score=10 if success else 9,
                                         failure_reason=None, randomization={}, scenario_metrics={})
                if success:
                    recorder.finish_episode(True)
                else:
                    recorder.discard_episode()
                self.calls.append(seed)
                return result

        bench = FakeBench()
        factory = mock.Mock(return_value=bench)
        with TemporaryDirectory() as td:
            output = Path(td) / "heldout"
            report = collect_task("2x5", 26000, output,
                                  benchmark_factory=factory, recorder_factory=FakeRecorder)
            self.assertEqual(report["successes"], 5)
            self.assertEqual(bench.calls, list(range(26000, 26006)))
            rows = [json.loads(line) for line in
                    (output / "a3_episode_metadata.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual([row["episode_index"] for row in rows], list(range(5)))
            self.assertEqual([row["seed"] for row in rows], list(range(26001, 26006)))
            self.assertTrue(FakeRecorder.created.kwargs["use_videos"])
            factory.assert_called_once_with(task="2x5", protocol="course-v1", profile="basic",
                                            max_steps=6000, success_hold_steps=20)


def fake_video_link(source: Path, destination: Path):
    """Windows CI 可能无 symlink 权限，测试中复制最小视频夹具代替挂载。"""
    import shutil
    shutil.copytree(source, destination)


@unittest.skipUnless(pa, "需 PyArrow 构造 left8 fixture")
class Left8Tests(unittest.TestCase):
    def make_source(self, root: Path):
        source = root / "heldout"
        (source / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
        (source / "data" / "chunk-000").mkdir(parents=True)
        videos = source / "videos"
        features = {
            "action": {"dtype": "float32", "shape": [16],
                       "names": [f"a{i}" for i in range(16)]},
            "observation.state": {"dtype": "float32", "shape": [16],
                                  "names": [f"s{i}" for i in range(16)]},
        }
        for camera in ("front", "left_wrist", "right_wrist"):
            features[f"observation.images.{camera}"] = {"dtype": "video"}
            # 与正式 LeRobot 目录保持一致，每路相机使用独立目录。
            chunk = videos / f"observation.images.{camera}" / "chunk-000"
            chunk.mkdir(parents=True)
            (chunk / "file-000.mp4").write_bytes(b"mp4")
        (source / "meta" / "info.json").write_text(json.dumps({
            "fps": 20, "total_episodes": 2, "total_frames": 4, "features": features,
        }), encoding="utf-8")
        (source / "meta" / "stats.json").write_text(json.dumps({
            "action": {"mean": list(range(16))},
            "observation.state": {"min": list(range(16))},
        }), encoding="utf-8")
        vec = pa.list_(pa.float32(), 16)
        pq.write_table(pa.table({
            "episode_index": [0, 0, 1, 1],
            "action": pa.array([[float(i) for i in range(16)]] * 4, type=vec),
            "observation.state": pa.array([[float(i + 16) for i in range(16)]] * 4, type=vec),
        }), source / "data" / "chunk-000" / "file-000.parquet")
        stat_vec = pa.list_(pa.float32(), 16)
        pq.write_table(pa.table({
            "episode_index": [0, 1],
            "dataset_from_index": [0, 2],
            "dataset_to_index": [2, 4],
            "stats/action/mean": pa.array([[float(i) for i in range(16)]] * 2, type=stat_vec),
            "stats/observation.state/max": pa.array([[float(i) for i in range(16)]] * 2,
                                                     type=stat_vec),
        }), source / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
        (source / "a3_episode_metadata.jsonl").write_text(
            '{"episode_index": 0, "seed": 26000}\n'
            '{"episode_index": 1, "seed": 26001}\n', encoding="utf-8")
        return source

    def test_convert_slices_data_and_metadata_without_touching_source(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            source = self.make_source(root)
            destination = root / "heldout_left8"
            convert_left8(source, destination, video_linker=fake_video_link)
            original = json.loads((source / "meta" / "info.json").read_text(encoding="utf-8"))
            converted = json.loads((destination / "meta" / "info.json").read_text(encoding="utf-8"))
            self.assertEqual(original["features"]["action"]["shape"], [16])
            self.assertEqual(converted["features"]["action"]["shape"], [8])
            self.assertEqual(converted["features"]["action"]["names"], [f"a{i}" for i in range(8)])
            rows = pq.read_table(destination / "data" / "chunk-000" / "file-000.parquet").to_pylist()
            self.assertTrue(all(len(row["action"]) == len(row["observation.state"]) == 8 for row in rows))
            stats = json.loads((destination / "meta" / "stats.json").read_text(encoding="utf-8"))
            self.assertEqual(len(stats["action"]["mean"]), 8)
            episode = pq.read_table(destination / "meta" / "episodes" / "chunk-000" /
                                    "file-000.parquet").to_pylist()[0]
            self.assertEqual(len(episode["stats/action/mean"]), 8)
            self.assertTrue((destination / "videos").is_dir())

    def test_audit_rejects_nonfinite_and_episode_gap(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            source = self.make_source(root)
            destination = root / "heldout_left8"
            convert_left8(source, destination, video_linker=fake_video_link)
            table_path = destination / "data" / "chunk-000" / "file-000.parquet"
            table = pq.read_table(table_path)
            rows = table["action"].to_pylist()
            rows[0][0] = float("nan")
            table = table.set_column(table.schema.get_field_index("action"), "action",
                                     pa.array(rows, type=pa.list_(pa.float32(), 8)))
            pq.write_table(table, table_path)
            with self.assertRaisesRegex(ValueError, "有限 8D"):
                audit_left8(destination)

            # 恢复数值后，再单独验证 sidecar 的连续编号约束。
            convert_rows = [[0.0] * 8 for _ in range(4)]
            table = table.set_column(table.schema.get_field_index("action"), "action",
                                     pa.array(convert_rows, type=pa.list_(pa.float32(), 8)))
            pq.write_table(table, table_path)
            (destination / "a3_episode_metadata.jsonl").write_text(
                '{"episode_index": 0, "seed": 26000}\n'
                '{"episode_index": 2, "seed": 26001}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "不连续"):
                audit_left8(destination)


if __name__ == "__main__":
    unittest.main()
