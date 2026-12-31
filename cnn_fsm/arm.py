import numpy as np
import mujoco as mj
from a3_dual_arm_sim.config import load_config
from a3_dual_arm_sim.sim.model import build_model
from a3_dual_arm_sim.contracts import LEFT_JOINTS


class Arm:
    """Pure kinematics on a separate model with no episode objects."""

    def __init__(self):
        self.m = build_model(load_config()).model
        self.d = mj.MjData(self.m)
        self.site = self.m.site("L_eef").id
        self.q = [self.m.joint(j).qposadr[0] for j in LEFT_JOINTS]
        self.v = [self.m.joint(j).dofadr[0] for j in LEFT_JOINTS]

    def fk(self, q):
        self.d.qpos[self.q] = q[:7]
        mj.mj_fwdPosition(self.m, self.d)
        return self.d.site_xpos[self.site].copy()

    def shift(self, q, delta):
        target = self.fk(q) + delta
        a = q[:7].astype(float)
        jac = np.empty((6, self.m.nv))
        for _ in range(3):
            error = target - self.fk(a)
            if np.linalg.norm(error) < 0.00002:
                break
            mj.mj_jacSite(self.m, self.d, jac[:3], jac[3:], self.site)
            J = jac[:, self.v]
            a += J.T @ np.linalg.solve(
                J @ J.T + 1e-6 * np.eye(6), np.r_[error, np.zeros(3)]
            )
        return a
