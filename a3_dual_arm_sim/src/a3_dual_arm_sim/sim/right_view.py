"""The calibrated low side view used by the vision policy and teleop preview."""

from __future__ import annotations

import mujoco
import numpy as np

from a3_dual_arm_sim.sim.randomization import AppearanceRandomizer


def _low_mount(model, camera):
    body = int(model.cam_bodyid[camera])
    if (
        model.body(body).name != "R_flange"
        or model.cam_mode[camera] != mujoco.mjtCamLight.mjCAMLIGHT_FIXED
    ):
        raise ValueError("The low side view requires the fixed R_flange wrist mount")
    # In flange coordinates, +Y is up at the nominal observation pose.
    backward = np.array([-0.510, 0.059, 0.035])
    backward /= np.linalg.norm(backward)
    right = np.cross([0.0, 1.0, 0.0], backward)
    right /= np.linalg.norm(right)
    axes = np.column_stack((right, np.cross(backward, right), backward))
    return body, np.array([0.0, -0.201, 0.085]), axes


def configure_right_view(env, preset):
    """Set the fixed optical mount before reset snapshots and randomizes the scene."""
    model = env.model
    camera = model.camera("right_wrist").id
    body = int(model.cam_bodyid[camera])
    if preset == "low-side":
        _, model.cam_pos[camera], axes = _low_mount(model, camera)
        mujoco.mju_mat2Quat(model.cam_quat[camera], axes.ravel())
        env._appearance_randomizer = AppearanceRandomizer(model)
    return {
        "body": model.body(body).name,
        "position_local_m": model.cam_pos[camera].tolist(),
        "quaternion_wxyz": model.cam_quat[camera].tolist(),
        "fovy_deg": float(model.cam_fovy[camera]),
    }


def render_low_right_preview(env):
    """Render from the low mount while preserving the recorded camera calibration."""
    camera = env.model.camera("right_wrist").id
    body, position, axes = _low_mount(env.model, camera)
    data = env.data
    flange_axes = data.xmat[body].reshape(3, 3)
    original_position = data.cam_xpos[camera].copy()
    original_axes = data.cam_xmat[camera].copy()
    try:
        data.cam_xpos[camera] = data.xpos[body] + flange_axes @ position
        data.cam_xmat[camera] = (flange_axes @ axes).ravel()
        return env._render_camera("right_wrist")
    finally:
        data.cam_xpos[camera] = original_position
        data.cam_xmat[camera] = original_axes
