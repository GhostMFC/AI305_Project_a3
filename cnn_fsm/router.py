import numpy as np
import torch
from torch import nn
from a3_dual_arm_sim.workflows.course_protocol import COURSE_BASE_TASKS
from .vision import Vision

NAMES = list(COURSE_BASE_TASKS) + ["bonus"]


def inputs(front, wrist):
    return (
        torch.from_numpy(np.concatenate([front[::2, ::2], wrist[::2, ::2]], 2).copy())
        .permute(2, 0, 1)
        .float()
        / 255
    )


def network():
    model = Vision()
    model.net[0] = nn.Conv2d(6, 12, 3, 2, 1)
    model.net[-1] = nn.Linear(128, len(NAMES) + 4)
    return model
