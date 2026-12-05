"""Draw visible MANO edges and wrist trails on the RGB frames."""

import subprocess
from contextlib import ExitStack, contextmanager

import cv2
import numpy as np
from video import frames, open_video, project

COLORS = [(240, 212, 57), (39, 154, 255)]


@contextmanager
def encoder(path, size, fps):
    width, height = size
    options = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pixel_format",
        "bgr24",
        "-video_size",
        f"{width}x{height}",
        "-framerate",
        str(fps),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "4",
        "-preset",
        "veryfast",
        "-crf",
        "16",
        "-vf",
        "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    with subprocess.Popen(options, stdin=subprocess.PIPE) as proc:
        try:
            yield proc.stdin
        finally:
            proc.stdin.close()
        if proc.wait():
            raise RuntimeError(f"ffmpeg failed to encode {path}")


class Overlay:
    def __init__(self, pose, scale):
        K = pose["K"]
        self.valid, self.faces = pose["valid"], pose["faces"]
        self.depth = pose["vertices_camera"][..., 2]
        self.vertices, self.joints = (
            (project(pose[key], K[0, 0], K[:2, 2]) + 0.5) * scale - 0.5
            for key in ("vertices_camera", "joints_camera")
        )

    def draw(self, image, i):
        image = image.copy()
        for side in sorted(np.flatnonzero(self.valid[i]), key=lambda s: -self.depth[i, s].mean()):
            xy = self.vertices[i, side]
            lo = np.maximum(0, np.floor(xy.min(0) - 3).astype(int))
            hi = np.minimum(image.shape[1::-1], np.ceil(xy.max(0) + 4).astype(int))
            if np.any(lo >= hi):
                continue
            roi = image[lo[1] : hi[1], lo[0] : hi[0]]
            mask = np.zeros(roi.shape[:2], np.uint8)
            triangles = np.rint((xy - lo) * 16).astype(np.int32)[self.faces]
            order = np.argsort(self.depth[i, side][self.faces].mean(1))[::-1]
            for triangle in triangles[order]:
                cv2.fillConvexPoly(mask, triangle, 0, shift=4)
                cv2.polylines(mask, [triangle], True, 130, 1, cv2.LINE_AA, 4)
            joints = np.rint((self.joints[i, side] - lo) * 16).astype(np.int32)
            for finger in range(1, 21, 4):
                chain = joints[[0, *range(finger, finger + 4)]]
                cv2.polylines(mask, [chain], False, 248, 2, cv2.LINE_AA, 4)
            alpha = mask[..., None] / 255
            roi[:] = roi * (1 - alpha) + np.array(COLORS[side]) * alpha
            start = max(0, i - 15)
            for t in range(i, start, -1):
                if not self.valid[t - 1, side]:
                    break
                a, b = np.rint(self.joints[t - 1 : t + 1, side, 0]).astype(int)
                cv2.line(image, a, b, COLORS[side], 1, cv2.LINE_AA)
            wrist = tuple(np.rint(self.joints[i, side, 0]).astype(int))
            cv2.circle(image, wrist, 3, COLORS[side], -1, cv2.LINE_AA)
        return image


def render(video, optimized, out, baseline=None):
    size = optimized["image_size_wh"].astype(int)
    scale = max(1, min(3, 1080 // max(size)))
    size = tuple(size * scale)
    overlay = Overlay(optimized, scale)
    with open_video(video) as cap, ExitStack() as stack:
        fps = cap.get(cv2.CAP_PROP_FPS)
        output = stack.enter_context(encoder(out / "hamer_temporal_mano.mp4", size, fps))
        if baseline is not None:
            before = Overlay(baseline, scale)
            comparison = stack.enter_context(
                encoder(out / "comparison.mp4", (2 * size[0], size[1] + 32), fps)
            )
        for i, frame in frames(cap, len(overlay.valid)):
            base = cv2.resize(frame, size, interpolation=cv2.INTER_CUBIC)
            after = overlay.draw(base, i)
            output.write(after.tobytes())
            if baseline is not None:
                panel = cv2.copyMakeBorder(
                    np.hstack([before.draw(base, i), after]),
                    32,
                    0,
                    0,
                    0,
                    cv2.BORDER_CONSTANT,
                    value=(30, 30, 30),
                )
                for x, label in [(0, "HaMeR"), (size[0], "Temporal HaMeR")]:
                    cv2.putText(
                        panel,
                        label,
                        (x + 10, 22),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.62,
                        (240, 240, 240),
                        1,
                        cv2.LINE_AA,
                    )
                comparison.write(panel.tobytes())
