"""Auxiliary standard-scene pose and layout predictor."""

import torch
from torch import nn
from .pose import Pose, center


class Standard(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = Pose()
        self.head = nn.Sequential(nn.Linear(256, 128), nn.SiLU(), nn.Linear(128, 6))

    def forward(self, x):
        a = (x - 0.45) * 3
        return self.head(
            torch.cat([self.backbone.source(a), self.backbone.target(a[:, :3])], 1)
        )

    def infer(self, feat):
        z = self(feat[None])[0]
        return (
            center + z[:4].numpy() / 100,
            float(z[4].sigmoid()),
            float(z[5].sigmoid()),
        )
