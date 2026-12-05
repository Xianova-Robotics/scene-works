"""Clean the static background and prepare depth-assisted MAtCha inputs."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from geometry import (
    MATCHA,
    C,
    R,
    camera,
    f,
    fit_inverse_depth,
    floor_mask,
    pp,
    save_image,
)
from scipy.ndimage import distance_transform_edt


def check_camera(reference, frame):
    def gray(image):
        return cv2.cvtColor(cv2.resize(image, (960, 540)), cv2.COLOR_BGR2GRAY)

    a, b = gray(reference), gray(frame)
    mask = np.full(a.shape, 255, "uint8")
    mask[80:400, 70:910] = 0  # omit the path of the walking person
    points = cv2.goodFeaturesToTrack(a, 1000, 0.01, 7, mask=mask)
    if points is None or len(points) < 20:
        raise ValueError("Too few static background features")
    tracked, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, points, None)
    p = points[ok.ravel() > 0]
    q = tracked[ok.ravel() > 0]
    if len(p) < 20:
        raise ValueError("Cannot track the static background")
    _, inliers = cv2.findHomography(p, q, cv2.RANSAC, 1)
    if inliers is None or inliers.sum() < max(20, 0.5 * len(p)):
        raise ValueError("Inconsistent background tracks")
    pixels = np.linalg.norm(q - p, axis=2).ravel()[inliers.ravel() > 0]
    error = float(np.percentile(pixels, 90))
    if error > 1:
        raise ValueError(
            f"Fixed-camera profile does not match: motion {error:.2f} pixels"
        )
    return error


def background(video):
    capture = cv2.VideoCapture(str(video))
    try:
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if count < 8:
            raise ValueError("Cannot decode enough frames")

        def frame(fraction):
            capture.set(cv2.CAP_PROP_POS_FRAMES, round(fraction * (count - 1)))
            ok, image = capture.read()
            if not ok or image.shape[1] * 9 != image.shape[0] * 16:
                raise ValueError("Expected a readable 16:9 lobby recording")
            return cv2.resize(image, (1920, 1080), interpolation=cv2.INTER_AREA)

        early = np.median([frame(t) for t in (0, 0.03, 0.06)], axis=0).astype("uint8")
        late = np.median([frame(t) for t in (0.91, 0.95, 1)], axis=0).astype("uint8")
        errors = [
            check_camera(early, img)
            for img in [frame(0.25), frame(0.5), frame(0.75), late]
        ]
        # The subject starts on the left and exits on the right in this camera setup.
        blend = np.clip((np.linspace(0, 1, early.shape[1]) - 0.43) / 0.08, 0, 1)[
            None, :, None
        ]
        return np.uint8(np.rint((1 - blend) * late + blend * early)), errors
    finally:
        capture.release()


def metric_depth(image):
    sys.path.insert(0, str(MATCHA / "Depth-Anything-V2"))
    from depth_anything_v2.dpt import DepthAnythingV2

    net = DepthAnythingV2(
        encoder="vitl", features=256, out_channels=[256, 512, 1024, 1024]
    )
    net.load_state_dict(
        torch.load(
            MATCHA / "Depth-Anything-V2/checkpoints/depth_anything_v2_vitl.pth",
            map_location="cpu",
            weights_only=True,
        )
    )
    net.cuda().eval()
    W, H = 1536, 864
    image = cv2.resize(image, (W, H), interpolation=cv2.INTER_AREA)
    ground = -(camera(W, H) @ R.T)[:, :, 2] / C[2]
    mask = floor_mask(W, H)
    core = cv2.erode(mask.astype("uint8"), np.ones((23, 23), "uint8")).astype(bool) & (
        ground > 0.037
    )
    with torch.inference_mode():
        predictions = [
            fit_inverse_depth(net.infer_image(image, input_size=size), ground, core)
            for size in (518, 840)
        ]
    if min(q for _, q in predictions) < 0.5:
        raise ValueError(
            "Source image is inconsistent with the lobby floor calibration"
        )
    inv = 0.4 * predictions[0][0] + 0.6 * predictions[1][0]
    inv[mask] = ground[mask]
    return (1 / np.clip(inv, 1 / 32, 1 / 1.8)).astype("float32")


def reproject(image, xyz, t):
    h, w = image.shape[:2]
    q = xyz - np.array(t, dtype="f")
    u = q[:, :, 0] / q[:, :, 2] * w * f + w * pp[0] - 0.5
    v = q[:, :, 1] / q[:, :, 2] * w * f + w * pp[1] - 0.5
    xi = np.rint(u).astype(int)
    yi = np.rint(v).astype(int)
    valid = (q[:, :, 2] > 0) & (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
    ids = np.flatnonzero(valid)
    dst = (xi + yi * w).ravel()[ids]
    # Resolve collisions by closest depth, with a deterministic source index for ties.
    order = np.lexsort((ids, q[:, :, 2].ravel()[ids], dst))
    first = np.r_[True, np.diff(dst[order]) != 0]
    ids = ids[order[first]]
    dst = dst[order[first]]
    mx = np.full(h * w, -1, "f")
    my = mx.copy()
    mx[dst] = ids % w + xi.ravel()[ids] - u.ravel()[ids]
    my[dst] = ids // w + yi.ravel()[ids] - v.ravel()[ids]
    mx = mx.reshape(h, w)
    my = my.reshape(h, w)
    holes = mx < 0
    inds = distance_transform_edt(holes, return_distances=False, return_indices=True)
    return cv2.remap(
        image,
        mx[tuple(inds)],
        my[tuple(inds)],
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def main(video):
    work = Path("work")
    work.mkdir()
    frames = Path("frames")
    frames.mkdir()
    bg, motion = background(video)
    save_image(work / "background.jpg", bg, [cv2.IMWRITE_JPEG_QUALITY, 97])
    depth = metric_depth(bg)
    np.save(work / "metric.npy", depth)
    w, h = 1152, 648
    image = cv2.resize(bg, (w, h), interpolation=cv2.INTER_AREA)
    xyz = (
        camera(w, h)
        * cv2.resize(depth, (w, h), interpolation=cv2.INTER_AREA)[:, :, None]
    )
    translations = [
        (0, 0, 0),
        (-0.25, 0, 0.02),
        (0.25, 0, 0.02),
        (0, -0.16, 0.10),
        (0.17, 0.12, -0.06),
        (-0.18, 0.12, -0.05),
        (0, 0.08, 0.24),
        (0.10, -0.10, -0.12),
        (-0.10, -0.13, 0.17),
    ]
    for i, t in enumerate(translations):
        view = image if i == 0 else reproject(image, xyz, t)
        save_image(frames / f"v{i:02}.jpg", view, [cv2.IMWRITE_JPEG_QUALITY, 96])
    print(
        json.dumps(
            {
                "video": str(video),
                "background_motion_p90_px": motion,
                "auxiliary_views": len(translations) - 1,
            }
        )
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
