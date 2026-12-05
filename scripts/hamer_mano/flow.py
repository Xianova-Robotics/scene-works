"""Track visible MANO surface points with forward/backward Lucas–Kanade flow."""

from collections import deque
from itertools import islice

import cv2
import numpy as np
from video import frames, open_video, project


def bind(points, triangles, depth):
    def cross(a, b):
        return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

    a = triangles[:, 1] - triangles[:, 0]
    b = triangles[:, 2] - triangles[:, 0]
    delta = points[:, None] - triangles[:, 0]
    area = cross(a, b)
    valid = abs(area) > 0.12
    area = np.where(valid, area, 1)
    u, v = cross(delta, b) / area, cross(a, delta) / area
    bary = np.stack([1 - u - v, u, v], axis=-1)
    inside = (bary.min(-1) >= 0) & valid
    # Perspective-correct weights; choose the nearest surface if projected faces overlap.
    weights = bary / depth
    face = np.where(inside, weights.sum(-1), -np.inf).argmax(1)
    hit = np.flatnonzero(inside.any(1))
    weights = weights[hit, face[hit]]
    return hit, face[hit], weights / weights.sum(1, keepdims=True)


def track_window(images, xy, depth, faces, valid):
    mask = np.zeros_like(images[0])
    cv2.fillConvexPoly(mask, cv2.convexHull(np.rint(xy[0]).astype(np.int32)), 255)
    mask = cv2.erode(mask, np.ones((5, 5), np.uint8))
    points = cv2.goodFeaturesToTrack(images[0], 28, 0.014, 3, mask=mask, blockSize=3)
    if points is None:
        return
    hit, face, bary = bind(points[:, 0], xy[0][faces], depth[faces])
    points = points[hit]
    origin, vertices = points.copy(), faces[face]
    lk = {"winSize": (9, 9), "maxLevel": 2, "criteria": (3, 24, 0.015)}
    for hop in range(1, len(images)):
        if not len(points) or not valid[hop]:
            break
        prev, curr = images[hop - 1], images[hop]
        next_points, ok, error = cv2.calcOpticalFlowPyrLK(prev, curr, points, None, **lk)
        back, back_ok, _ = cv2.calcOpticalFlowPyrLK(curr, prev, next_points, None, **lk)
        expected = (xy[hop][vertices] * bary[..., None]).sum(1)
        keep = (
            ok[:, 0].astype(bool)
            & back_ok[:, 0].astype(bool)
            & (error[:, 0] < 15)
            & (np.linalg.norm(back[:, 0] - points[:, 0], axis=1) < 0.65)
            & (np.linalg.norm(next_points[:, 0] - expected, axis=1) < 7)
        )
        points, origin, vertices, bary = (x[keep] for x in (next_points, origin, vertices, bary))
        if hop in (1, 3, 6) and len(points):
            yield hop, vertices, bary, (points - origin)[:, 0]


def surface_flow(video, pose):
    vertices, K = pose["vertices_camera"], pose["K"]
    xy = project(vertices, K[0, 0], K[:2, 2]).astype(np.float32)
    groups = []
    with open_video(video) as cap:
        gray = (cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for _, im in frames(cap, len(xy)))
        window = deque(islice(gray, 7))
        for i, present in enumerate(pose["valid"]):
            for s in np.flatnonzero(present):
                for hop, vi, bary, displacement in track_window(
                    window, xy[i:, s], vertices[i, s, :, 2], pose["faces"], pose["valid"][i:, s]
                ):
                    index = np.tile([i, i + hop, s], (len(vi), 1))
                    groups.append((index, vi, bary, displacement))
            window.popleft()
            image = next(gray, None)
            if image is not None:
                window.append(image)
    if not groups:
        return tuple(np.empty((0, n), dtype=t) for n, t in ((3, int), (3, int), (3, float), (2, float)))
    return tuple(np.concatenate(group) for group in zip(*groups))
