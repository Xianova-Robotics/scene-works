"""Collect paired fingertip crop measurements in source-image pixels."""

import sys

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision
from video import crop, frames, open_video


def measure(video, boxes, model_path):
    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.6,
    )
    tips = np.full((*boxes.shape[:2], 2, 5, 2), np.nan, np.float32)
    with vision.HandLandmarker.create_from_options(options) as net, open_video(video) as cap:
        for i, frame in frames(cap, len(boxes)):
            for side, box in enumerate(boxes[i]):
                if not np.isfinite(box).all():
                    continue
                center = (box[:2] + box[2:4]) / 2
                span = max(box[2:4] - box[:2])
                other = boxes[i, 1 - side]
                other_center = (other[:2] + other[2:4]) / 2
                for view, size in enumerate((2.0, 2.5)):
                    patch, scale, origin = crop(frame, center, span * size)
                    rgb = cv2.cvtColor(patch[:, ::-1] if view else patch, cv2.COLOR_BGR2RGB)
                    hands = net.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                    best = 0.48 * span
                    for hand in hands.hand_landmarks:
                        uv = 256 * np.array([(p.x, p.y) for p in hand])
                        if view:
                            uv[:, 0] = 255 - uv[:, 0]
                        uv = uv / scale + origin
                        mid = (uv.max(0) + uv.min(0)) / 2
                        dist = np.linalg.norm(mid - center)
                        if dist < best:
                            best = dist
                            correct = not np.isfinite(other_center).all() or dist + 2 < np.linalg.norm(
                                mid - other_center
                            )
                            tips[i, side, view] = uv[4::4] if correct else np.nan
    return tips


if __name__ == "__main__":
    video, boxes, model_path, destination = sys.argv[1:]
    cv2.setNumThreads(1)
    np.save(destination, measure(video, np.load(boxes), model_path))
