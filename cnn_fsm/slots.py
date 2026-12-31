"""Rectify the fixed Basic front camera into four aligned strips."""

import torch, numpy as np
from pathlib import Path
from torch import nn
import torch.nn.functional as F


def net():
    return nn.Sequential(
        nn.Conv1d(32, 48, 3, padding=1),
        nn.BatchNorm1d(48),
        nn.SiLU(),
        nn.Conv1d(48, 32, 3, padding=1),
        nn.BatchNorm1d(32),
        nn.SiLU(),
        nn.Conv1d(32, 1, 1),
    )


def strips(images, xy, cam):
    x = (
        xy[:, 0, None, None, None]
        + np.arange(4)[None, :, None, None] * 0.0544
        - 0.0816
        + np.linspace(-0.018, 0.018, 8)
    )
    y = xy[:, 1, None, None, None] + (np.arange(20)[None, None, :, None] - 9.5) * 0.0088
    z = np.array([0.772, 0.782, 0.788, 0.794])[:, None]
    xyz = np.stack(np.broadcast_arrays(x[..., None, :], y[..., None, :], z), -1)
    p = (xyz - cam["center"]) @ cam["rotation"]
    uv = 64 + p[..., :2] * [-1, 1] * cam["focal"] / p[..., 2:]
    grid = torch.tensor(
        (uv.reshape(len(xy), 80, 32, 2) + 0.25) / 64 - 1, dtype=torch.float32
    )
    color = images[:, 0:1] - images[:, 2:3]
    return (
        F.grid_sample(color, grid, align_corners=False)
        .reshape(-1, 20, 32)
        .transpose(1, 2)
    )


class Slots:
    def __init__(self, path):
        self.cam = dict(np.load(Path(path) / "camera.npz"))
        self.model = net()
        self.model.load_state_dict(
            torch.load(Path(path) / "slots.pt", map_location="cpu", weights_only=True)
        )
        self.model.eval()

    def predict(self, feat, pos):
        return (
            self.model(strips(feat[None], pos[None, :2], self.cam))
            .sigmoid()
            .flatten()
            .numpy()
        )
