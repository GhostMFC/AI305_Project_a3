import numpy as np


def edges(im):
    rgb = im.astype(float)
    gray = rgb.mean(2)
    wall = (rgb[:, :, 2] > 135) & (gray > 130)
    right = np.where(wall[35:80, 125:174], np.arange(125, 174), 0).max(1)
    down = np.where(wall[85:140, 30:120], np.arange(85, 140)[:, None], 0).max(0)
    return [np.mean(a[np.abs(a - np.median(a)) <= 3]) for a in (right, down)]
