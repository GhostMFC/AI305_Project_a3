"""Interactive cookie-transfer episodes written with the canonical A3 recorder."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from secrets import randbelow

import numpy as np
from gymnasium.spaces import Box

from a3_dual_arm_sim.contracts import RIGHT_WRIST_IMAGE, EpisodeContext
from a3_dual_arm_sim.controllers.teleop import KeyboardTeleopPolicy
from a3_dual_arm_sim.data.recording import LeRobotV3Recorder
from a3_dual_arm_sim.sim.right_view import configure_right_view, render_low_right_preview
from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark

FINE_TRANSLATION_M = 0.001


class TeleopCapture:
    """Own the simulator and recorder; the window supplies only operator commands."""

    def __init__(self, args, output: Path | None):
        self.args = args
        self.output = output
        self.benchmark = make_cookie_benchmark(
            args.task,
            profile=args.profile,
            max_steps=args.max_steps,
        )
        self.benchmark.config = replace(self.benchmark.config, horizon=args.max_steps)
        self.env = self.benchmark.create_env(render_cameras=True)
        # Shadows require additional mesh passes for every view. Apply this before
        # creating a renderer so the selection also covers the recorded cameras.
        if args.render_quality == "fast":
            self.env.model.light_castshadow[:] = False
        self.env.action_mode = "cartesian_delta"
        self.env.action_space = Box(-1.0, 1.0, shape=(14,), dtype=np.float64)
        self.env.task_config = replace(
            self.env.task_config,
            require_released=True,
            require_right_released=True,
            terminate_on_success=False,
        )
        self.policy = KeyboardTeleopPolicy(speed=0.30, gripper_step=0.20)
        self.recorder = None
        self.num_saved = 0
        self.num_attempts = 0
        self.used_seeds: set[int] = set()
        self.fps = self.env.config.control_hz
        self.capture_view = "low-side" if args.right_view == "low-side" else "original"
        self.repo_id = f"local/a3-teleop-{args.task}"
        self.task_text = (
            "Transfer 20 cookies into the 2x10 target box. Release ten upright cookies in each "
            "target column and leave 60 in the source box."
            if args.task == "2x10"
            else "transfer 10 cookies into target box"
        )
        if output is not None:
            (output / "session.json").write_text(
                json.dumps(
                    {
                        "task_layout": args.task,
                        "profile": args.profile,
                        "task_instruction": self.task_text,
                        "fps": self.fps,
                        "max_steps": args.max_steps,
                        "preview_right_view": args.right_view,
                        "recorded_right_view": self.capture_view,
                        "render_quality": args.render_quality,
                        "keep_incomplete": args.keep_incomplete,
                        "repo_id": self.repo_id,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            print(f"Session: {output}\nDataset: {output / 'dataset'}", flush=True)
        try:
            mount = (
                "low-side" if output is None and args.right_view == "preview" else self.capture_view
            )
            configure_right_view(self.env, mount)
            self.seed = args.seed if args.seed is not None else self._sample_seed()
            self._reset()
        except BaseException:
            self.env.close()
            raise

    def _sample_seed(self):
        seed = randbelow(2**31)
        while seed in self.used_seeds:
            seed = randbelow(2**31)
        return seed

    def _reset(self):
        self.used_seeds.add(self.seed)
        self.context = EpisodeContext(self.seed, self.task_text, self.env.action_mode)
        self.reset_options = self.benchmark.reset_options(self.seed)
        self.observation, self.info = self.env.reset(seed=self.seed, options=self.reset_options)
        self.scene = {
            **self.env.randomization_metadata,
            "target_layout": self.args.task,
            "reset_options": self.reset_options,
            "recorded_right_view": self.capture_view,
            "render_quality": self.args.render_quality,
        }
        self.policy.reset(self.context)
        self.policy.grippers[:] = [1.0, 1.0]
        self.steps = 0
        self.phase = "ready"
        self.message = "Start when the scene is ready."
        camera = self.env.model.camera("front").id
        forward = -self.env.data.cam_xmat[camera].reshape(3, 3)[:2, 2]
        forward /= np.linalg.norm(forward)
        self.front_axes = np.vstack((forward, (-forward[1], forward[0])))
        self._update_preview()

    @property
    def in_progress(self):
        return self.phase in ("active", "paused")

    @property
    def score(self):
        return int(self.info["cookies_in_target"])

    def _update_preview(self):
        self.right_preview = (
            render_low_right_preview(self.env)
            if self.output is not None and self.args.right_view == "preview"
            else self.observation[RIGHT_WRIST_IMAGE]
        )

    def start_or_pause(self):
        self.policy.clear_motion()
        if self.phase == "active":
            self.phase = "paused"
            self.message = "Paused. Resume to continue this episode."
            return
        if self.phase == "done":
            return
        if self.phase == "ready":
            if self.output is not None:
                if self.recorder is None:
                    self.recorder = LeRobotV3Recorder(
                        self.output / "dataset",
                        repo_id=self.repo_id,
                        fps=self.fps,
                        image_height=self.env.config.image_height,
                        image_width=self.env.config.image_width,
                        use_videos=True,
                        resume=self.num_saved > 0,
                        streaming_encoding=True,
                    )
                self.recorder.start_episode(self.context, "human_teleop")
            self.num_attempts += 1
        self.phase = "active"
        self.message = "Hold a control to move. Release to stop moving."

    def next_scene(self, *, same_seed: bool):
        if self.in_progress:
            self.finish("retry" if same_seed else "new_scene", save=False)
        if not same_seed:
            self.seed = self._sample_seed()
        self._reset()

    def tick(self, drag_xy, *, fine: bool, nudge_xyz=None):
        previous = self.observation
        action = self.policy.act(previous, self.task_text).reshape(2, 7)
        speed = self.policy.speed
        targets = (
            (0, 1) if self.policy.selected == "both" else (int(self.policy.selected == "right"),)
        )
        action[list(targets), :2] += speed * drag_xy
        nudge_scale = FINE_TRANSLATION_M / self.env.config.cartesian_translation_scale_m
        translation_limit = min(speed, nudge_scale) if fine else speed
        lengths = np.linalg.norm(action[:, :3], axis=1, keepdims=True)
        action[:, :3] /= np.maximum(1.0, lengths / translation_limit)
        if fine:
            action[:, 3:6] *= 0.3
        if nudge_xyz is not None:
            action[list(targets), :3] = nudge_scale * np.asarray(nudge_xyz)
        action[:, :2] = action[:, :2] @ self.front_axes
        self.observation, _, terminated, truncated, self.info = self.env.step(
            action.clip(-1.0, 1.0).ravel()
        )
        self.steps += 1
        if self.recorder is not None:
            self.recorder.add_frame(previous, self.info["applied_action"])
        self._update_preview()
        if self.recorder is not None and self.recorder.dropped_camera_frames:
            return "camera_frames_dropped"
        if self.benchmark.episode_succeeded(self.info):
            return "success"
        if terminated:
            return "safety_stop"
        if truncated:
            return "time_limit"
        return None

    def finish(self, reason: str, *, save: bool):
        if not self.in_progress:
            return
        success = self.benchmark.episode_succeeded(self.info)
        saved = bool(
            save
            and self.steps
            and self.recorder is not None
            and (success or self.args.keep_incomplete)
        )
        row = {
            "attempt": self.num_attempts,
            "dataset_episode": self.num_saved if saved else None,
            "seed": self.seed,
            "frames": self.steps,
            "score": self.score,
            "required_cookies": self.benchmark.required_cookies,
            "cookies_in_source": int(self.info["cookies_in_source"]),
            "success": success,
            "reason": reason,
            "safety_reason": self.info.get("safety_reason"),
        }
        if self.recorder is not None:
            if saved:
                self.recorder.set_episode_metadata(
                    {
                        **self.scene,
                        **row,
                        "cookies_in_target": self.score,
                        "target_column_counts": self.info.get("target_column_counts"),
                        "target_slot_occupancy": list(self.info["target_slot_occupancy"]),
                        "target_touches_all_walls": self.info["target_touches_all_walls"],
                        "success_hold_count": self.info["success_hold_count"],
                    }
                )
                self.recorder.finish_episode(success=success)
                # Finalize each saved episode so the dataset is readable while the window stays open.
                self.recorder.close()
                self.recorder = None
                self.num_saved += 1
                (self.output / "dataset" / "collection_summary.json").write_text(
                    json.dumps(
                        {
                            "schema_version": 2,
                            "task": "cookie_transfer",
                            "policy": "human_teleop",
                            "repo_id": self.repo_id,
                            "target_layout": self.args.task,
                            "task_instruction": self.task_text,
                            "required_success_hold_steps": self.env.task_config.success_hold_steps,
                            "stored_action_mode": "joint_position",
                            "use_videos": True,
                            "recorded_right_view": self.capture_view,
                            "render_quality": self.args.render_quality,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
            else:
                self.recorder.discard_episode()
        if self.output is not None:
            with (self.output / "attempts.jsonl").open("a", encoding="utf-8") as stream:
                print(json.dumps(row), file=stream)
        print(json.dumps(row), flush=True)
        self.phase = "done"
        self.policy.clear_motion()
        self.message = {
            "success": "Task complete." + (" Saved." if saved else ""),
            "safety_stop": "Simulation stopped. " + str(self.info.get("safety_reason") or ""),
            "camera_frames_dropped": "Camera encoding fell behind. This episode was discarded.",
            "time_limit": "Reached the step limit." + (" Saved." if saved else ""),
        }.get(reason, "Episode saved." if saved else "Episode ended.")

    def close(self):
        try:
            if self.in_progress:
                self.finish("quit", save=False)
        finally:
            try:
                if self.recorder is not None:
                    self.recorder.close()
            finally:
                self.env.close()
