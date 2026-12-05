"""Render the packaged MuJoCo scene and check the wheel contacts and rolling motion."""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import mujoco as mj
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation

# eye, target and vertical FOV along the camera path in hallway coordinates
KEYS = np.array(
    [
        [0, 0.72, -5.18, 1.57, 1.04, 1.75, 0.06, 27.0],
        [2, 0.70, -4.90, 1.55, 0.85, 1.52, 0.08, 27.0],
        [5.3, -0.58, -3.01, 1.24, 0.20, 0.65, 0.40, 26.5],
        [8, -0.59, -2.67, 1.09, 0.04, 0.40, 0.40, 27.1],
        [11, 0.40, -2.83, 1.60, 0.12, 0.25, 0.36, 26.2],
        [14.3, 1.07, -3.68, 1.49, 0.39, 1.03, 0.43, 24.3],
        [17, 1.05, -3.00, 1.42, 0.72, 3.13, 0.56, 23.8],
        [19.6, 0.75, -2.41, 1.30, 0.96, 5.53, 0.52, 20.6],
        [23, 0.77, -4.80, 1.52, 0.91, 1.73, 0.13, 27.3],
    ]
)


def aim(model, data, cid, basis, pose):
    eye = pose[:3] @ basis
    back = eye - pose[3:6] @ basis
    back /= np.linalg.norm(back)
    right = np.cross(basis[2], back)
    right /= np.linalg.norm(right)
    rotation = Rotation.from_matrix(
        np.stack([right, np.cross(back, right), back], axis=1)
    )
    model.cam_pos[cid] = eye
    model.cam_quat[cid] = rotation.as_quat()[[3, 0, 1, 2]]
    model.cam_intrinsic[cid, :2] = model.cam_sensorsize[cid, 1] / (
        2 * np.tan(np.deg2rad(pose[6] / 2))
    )
    model.cam_intrinsic[cid, 2:] = 0
    mj.mj_forward(model, data)


def grounded_wheels(model, data):
    floor = model.geom("floor").id
    wheels = set()
    for contact in data.contact:
        if floor in (contact.geom1, contact.geom2) and contact.dist <= 1e-5:
            other = contact.geom2 if contact.geom1 == floor else contact.geom1
            wheels.add(model.geom(other).name.split("_wheel")[0])
    return wheels


def validate(archive, output, mode):
    with TemporaryDirectory(dir=output.parent) as tmp, ZipFile(archive) as bundle:
        if bundle.testzip() is not None:
            raise ValueError("Corrupt scene archive")
        bundle.extractall(tmp)
        model = mj.MjModel.from_xml_path(str(Path(tmp) / "scene.xml"))
        data = mj.MjData(model)
        dt = model.opt.timestep
        base = model.body("base").id
        for _ in range(round(0.55 / dt)):
            mj.mj_step(model, data)
        expected = {f"collision_caster_{i:02d}" for i in range(1, 6)}
        wheels = grounded_wheels(model, data)
        if not expected.issubset(wheels) or model.njnt != 12:
            raise ValueError(f"Incorrect chair joints or floor contacts: {wheels}")
        start = data.qpos.copy()
        roll = [model.joint(f"caster_{i:02d}_roll").qposadr[0] for i in range(1, 6)]
        base_dof = model.joint("free_base").dofadr[0]
        base_pos = model.joint("free_base").qposadr[0]
        max_tilt = 0.0
        fps = 24
        tour_seconds = {"tour": 23, "test": 9, "push": 0}[mode]
        push_seconds = 0 if mode == "tour" else 5
        frames = (tour_seconds + push_seconds) * fps
        cid = model.camera("offset").id
        right = data.cam_xmat[cid].reshape(3, 3)[:, 0].copy()
        right[2] = 0
        right /= np.linalg.norm(right)
        up = np.array([0, 0, 1])
        basis = np.stack([right, np.cross(up, right), up])
        path = PchipInterpolator(KEYS[:, 0], KEYS[:, 1:], axis=0)
        width, height = 1920, 1080
        temp = Path(tmp) / "render.mp4"
        with (
            mj.Renderer(model, width=width, height=height) as renderer,
            subprocess.Popen(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-y",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-s",
                    f"{width}x{height}",
                    "-r",
                    str(fps),
                    "-i",
                    "-",
                    "-c:v",
                    "libx264",
                    "-threads",
                    "4",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "18",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(temp),
                ],
                stdin=subprocess.PIPE,
            ) as enc,
        ):
            for k in range(frames):
                t = k - tour_seconds * fps
                if t < 0:
                    aim(
                        model, data, cid, basis, path(23 * k / (tour_seconds * fps - 1))
                    )
                    camera_id = cid
                else:
                    for step in range(round(t / fps / dt), round((t + 1) / fps / dt)):
                        sec = step * dt
                        speed = min(0.55, max(0, (sec - 0.6) * 0.48))
                        data.xfrc_applied[base, 0] = (
                            np.clip(42 * (speed - data.qvel[base_dof]), 0, 18)
                            if 0.6 < sec < 3.95
                            else 0
                        )
                        mj.mj_step(model, data)
                        max_tilt = max(
                            max_tilt,
                            np.degrees(np.arccos(np.clip(data.xmat[base, 8], -1, 1))),
                        )
                    camera_id = model.camera("video").id
                renderer.update_scene(data, camera=camera_id)
                enc.stdin.write(renderer.render().tobytes())
            enc.stdin.close()
            if enc.wait():
                raise RuntimeError("Video encoder failed")
        distance = float(np.linalg.norm((data.qpos - start)[base_pos : base_pos + 2]))
        rotations = np.abs((data.qpos - start)[roll])
        if not np.isfinite(data.qpos).all() or any(w.number for w in data.warning):
            raise ValueError("Invalid simulation state")
        if push_seconds and (distance <= 1 or max_tilt >= 2 or rotations.min() <= 1):
            raise ValueError("Push test failed")
        subprocess.run(
            ["ffmpeg", "-v", "error", "-xerror", "-i", str(temp), "-f", "null", "-"],
            check=True,
        )
        probe = json.loads(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=width,height,nb_frames",
                    "-of",
                    "json",
                    str(temp),
                ]
            )
        )["streams"][0]
        if (probe["width"], probe["height"], int(probe["nb_frames"])) != (
            width,
            height,
            frames,
        ):
            raise ValueError("Incomplete movie")
        temp.replace(output)
        print(
            json.dumps(
                {
                    "wheel_floor_contacts": sorted(wheels),
                    "push_distance_m": distance,
                    "roll_rad": rotations.tolist(),
                    "max_tilt_deg": max_tilt,
                    **probe,
                }
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=["test", "push", "tour"], default="test")
    args = parser.parse_args()
    validate(args.archive, args.output, args.mode)
