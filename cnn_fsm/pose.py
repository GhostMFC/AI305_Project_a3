import numpy as np
import torch
from torch import nn

center = np.float32([0.16, 0.315, 0.095, 0.10])


def encoder(c):
    layers = []
    for w in [16, 24, 32, 48]:
        layers.extend([nn.Conv2d(c, w, 3, 2, 1), nn.BatchNorm2d(w), nn.SiLU()])
        c = w
    return nn.Sequential(*layers, nn.Flatten(), nn.Linear(48 * 8 * 8, 128), nn.SiLU())


class Pose(nn.Module):
    def __init__(self):
        super().__init__()
        self.source = encoder(6)
        self.target = encoder(3)
        self.a = nn.Linear(128, 82)
        self.b = nn.Linear(128, 2)

    def forward(self, x):
        x = (x - 0.45) * 3
        a = self.a(self.source(x))
        b = self.b(self.target(x[:, :3]))
        return torch.cat([a[:, :2], b, a[:, 2:]], 1)
