"""Detect and associate left/right hand boxes in the detector's Python environment."""

import sys
from itertools import islice

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO
from video import frames, open_video


def associate(detections, previous, age):
    """Use handedness at acquisition and recent motion for short ambiguous intervals."""
    boxes = np.full((2, 5), np.nan, np.float32)
    centers = (detections[:, :2] + detections[:, 2:4]) / 2
    spans = (detections[:, 2:4] - detections[:, :2]).max(axis=1)
    cost = np.broadcast_to(1 - detections[:, 4], (2, len(centers))).copy()
    for side in (0, 1):
        mismatch = detections[:, 5] != side
        if age[side] > 7:
            cost[side] += 2 * mismatch
        else:
            distance = np.linalg.norm(centers - previous[side], axis=1)
            cost[side] += 0.5 * mismatch + distance / np.maximum(spans, 8)
    # Independent missing-hand choices permit one hand or no hands in a frame.
    rows, cols = linear_sum_assignment(np.pad(cost, ((0, 0), (0, 2)), constant_values=1.6))
    age += 1
    for side, column in zip(rows, cols):
        if column < len(centers):
            boxes[side] = detections[column, :5]
            previous[side], age[side] = centers[column], 0
    return boxes


def detect(video, weights):
    model = YOLO(weights)
    previous, age = np.zeros((2, 2)), np.full(2, 8)
    rows = []
    with open_video(video) as cap:
        source = (image for _, image in frames(cap, int(cap.get(cv2.CAP_PROP_FRAME_COUNT))))
        while batch := list(islice(source, 8)):
            results = model.predict(
                batch, imgsz=960, conf=0.08, agnostic_nms=True, device=0, verbose=False
            )
            for result in results:
                rows.append(associate(result.boxes.data.cpu().numpy(), previous, age))
    return np.stack(rows)


if __name__ == "__main__":
    video, weights, destination = sys.argv[1:]
    np.save(destination, detect(video, weights))
