"""Calibration and image geometry for the fixed-camera lobby recording."""

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MATCHA = ROOT / ".runtime/MAtCha"
calibration = json.loads((HERE / "camera.json").read_text())
M = np.array(calibration["matrix"])
C = M[:3, 3]
R = M[:3, :3] @ np.diag([1, -1, -1])
corn = np.array(calibration["corners"])
f = -corn[0, 2]
pp = np.array([-corn[:, 0].min(), corn[:, 1].max()])
REFERENCE = (960, 540)
BIN_CROP = (42, 111, 188, 305)  # pixel coordinates on the reference image
FLOOR = [
    [0, 345],
    [35, 302],
    [81, 285],
    [172, 281],
    [192, 264],
    [231, 274],
    [248, 260],
    [248, 192],
    [282, 186],
    [335, 181],
    [382, 158],
    [405, 159],
    [423, 120],
    [636, 120],
    [670, 133],
    [718, 158],
    [725, 169],
    [753, 174],
    [780, 200],
    [928, 287],
    [959, 310],
    [959, 539],
    [0, 539],
]


def ray_grid(x, y, width):
    return np.stack(
        [
            ((x + 0.5) / width - pp[0]) / f,
            ((y + 0.5) / width - pp[1]) / f,
            np.ones_like(x),
        ],
        axis=-1,
    )


def camera(width, height):
    y, x = np.indices((height, width), dtype="f")
    return ray_grid(x, y, width)


def floor_mask(width, height):
    a = np.zeros((height, width), "uint8")
    cv2.fillPoly(a, [np.int32(np.array(FLOOR) * [width / 960, height / 540])], 1)
    return a.astype(bool)


def bin_slices(width):
    x0, y0, x1, y1 = np.rint(np.array(BIN_CROP) * width / 960).astype(int)
    return slice(y0, y1), slice(x0, x1)


def read_image(path, flags=cv2.IMREAD_COLOR):
    image = cv2.imread(str(path), flags)
    if image is None:
        raise ValueError(f"Cannot read image: {path}")
    return image


def save_image(path, image, params=()):
    if not cv2.imwrite(str(path), image, params):
        raise OSError(f"Cannot write {path}")


def fit_inverse_depth(disparity, ground, training):
    valid = np.isfinite(disparity) & np.isfinite(ground) & training
    X = disparity[valid][::7].astype("float64")
    Y = ground[valid][::7].astype("float64")
    if X.size < 40 or X.std() < 1e-12 or Y.std() < 1e-12:
        raise ValueError("Insufficient variation in floor depth for registration")
    center, scale = np.median(X), X.std()
    norm = (X - center) / scale
    slope, offset = least_squares(
        lambda a: a[0] * norm + a[1] - Y, [0.05, 0.12], loss="soft_l1", f_scale=0.005
    ).x
    return slope * (disparity - center) / scale + offset, float(np.corrcoef(X, Y)[0, 1])
