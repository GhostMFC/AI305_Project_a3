import torch
from torch import nn


def crop(rgb):
    # Front camera target workspace, including both boxes and rotated layouts.
    return (
        torch.tensor(rgb[65:193, :128].copy(), dtype=torch.float32).permute(2, 0, 1)
        / 255
    )


class Vision(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        ch = 3
        for width in (12, 24, 32, 48):
            layers.extend(
                [nn.Conv2d(ch, width, 3, 2, 1), nn.BatchNorm2d(width), nn.SiLU()]
            )
            ch = width
        self.net = nn.Sequential(
            *layers,
            nn.Flatten(),
            nn.Linear(48 * 8 * 8, 128),
            nn.SiLU(),
            nn.Linear(128, 9),
        )

    def forward(self, x):
        return self.net((x - 0.45) * 3)


def group(item):
    return {"two-boxes": 1, "rotated-target": 2}.get(item["layout"], 0)
