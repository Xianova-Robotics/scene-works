"""Shared frame decoding, crops and pinhole projection."""

from contextlib import contextmanager

import cv2
import numpy as np


@contextmanager
def open_video(path):
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open video: {path}")
        yield capture
    finally:
        capture.release()


def frames(capture, count):
    for index in range(count):
        ok, frame = capture.read()
        if not ok:
            raise ValueError(f"Video ended before frame {index} (expected {count})")
        yield index, frame
    if capture.read()[0]:
        raise ValueError(f"Video has more than the expected {count} frames")


def crop(frame, center, span):
    scale = 256 / span
    origin = center - span / 2
    transform = np.float32([[scale, 0, -scale * origin[0]], [0, scale, -scale * origin[1]]])
    return cv2.warpAffine(frame, transform, (256, 256)), scale, origin


def project(xyz, focal, center):
    return xyz[..., :2] / xyz[..., 2:] * focal + center
