"""Play the tracked chair and SMPL-H in MuJoCo, or use --render OUTPUT.mp4."""

import argparse
import subprocess
import time
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


class Episode:
    def __init__(self, directory=None):
        base = Path(directory or Path(__file__).parent)
        self.model = m = mj.MjModel.from_xml_path(str(base / "mujoco/scene_human.xml"))
        self.data = mj.MjData(m)
        with np.load(base / "motion.npz") as a:
            self.vertices = a["vertices"]
            self.pelvis = a["pelvis"]
            self.chair_xy = a["chair_xy"]
            self.yaw = a["chair_yaw"]  # continuous, unwrapped radians
            self.rate = float(a["fps"])
        self.wheel_address, self.wheel_angles = self.rolling_casters()
        self.mesh_id = mid = m.mesh("episode_person_mesh").id
        self.person = m.body("episode_person").mocapid[0]
        self.base_qpos = m.joint("free_base").qposadr[0]
        self.vert = slice(
            m.mesh_vertadr[mid], m.mesh_vertadr[mid] + m.mesh_vertnum[mid]
        )
        self.norm = slice(
            m.mesh_normaladr[mid], m.mesh_normaladr[mid] + m.mesh_normalnum[mid]
        )
        face = slice(m.mesh_faceadr[mid], m.mesh_faceadr[mid] + m.mesh_facenum[mid])
        self.faces = m.mesh_face[face]
        self.face_normals = m.mesh_facenormal[face].ravel()
        self.rotation = Rotation.from_quat(m.mesh_quat[mid][[1, 2, 3, 0]]).as_matrix()
        self.offset = m.mesh_pos[mid]
        local = m.mesh_vert[self.vert] @ self.rotation.T + self.offset
        err, self.order = cKDTree(self.vertices[0] - self.pelvis[0]).query(local)
        if err.max() > 0.0001:
            raise ValueError("MuJoCo mesh does not match the SMPL-H motion")
        self.set_time(0)

    def rolling_casters(self):
        # Kinematic no-slip estimate. The RGB track observes the base, not individual wheels.
        m = self.model
        addresses, tracks = [], []

        def rotate(xy, a):
            c, s = np.cos(a), np.sin(a)
            return np.stack(
                (c * xy[..., 0] - s * xy[..., 1], s * xy[..., 0] + c * xy[..., 1]),
                axis=-1,
            )

        for i in range(1, 6):
            prefix = f"caster_{i:02d}"
            swivel, roll = m.joint(prefix + "_swivel"), m.joint(prefix + "_roll")
            pivot = swivel.pos[:2]
            arm = roll.pos[:2] - pivot
            ground_pivot = self.chair_xy + rotate(pivot, self.yaw)
            travel = np.gradient(ground_pivot, axis=0)
            speed = np.linalg.norm(travel, axis=1)
            # The wheel centre trails its swivel pivot. Hold steering during near-stationary frames.
            heading = (
                np.arctan2(travel[:, 1], travel[:, 0])
                - self.yaw
                - np.arctan2(-arm[1], -arm[0])
            )
            steering = np.zeros(len(travel))
            for k in range(1, len(travel)):
                error = np.angle(np.exp(1j * (heading[k] - steering[k - 1])))
                gain = 1 - np.exp(-speed[k] / np.linalg.norm(arm))
                steering[k] = steering[k - 1] + gain * error
            angle = self.yaw + steering
            center = ground_pivot + rotate(arm, angle)
            axle = roll.axis
            forward = rotate(
                np.array([axle[1], -axle[0]]), (angle[1:] + angle[:-1]) * 0.5
            )
            radius = m.geom("collision_" + prefix + "_wheel_0").size[0]
            spin = np.r_[
                0.0, np.cumsum((np.diff(center, axis=0) * forward).sum(1) / radius)
            ]
            tracks.extend((steering, spin))
            addresses.extend((swivel.qposadr[0], roll.qposadr[0]))
        return addresses, np.asarray(tracks).T

    def set_time(self, seconds):
        m, d = self.model, self.data
        frame = np.clip(seconds * self.rate, 0, len(self.vertices) - 1)
        i = int(frame)
        j = min(i + 1, len(self.vertices) - 1)
        u = frame - i
        center = (1 - u) * self.pelvis[i] + u * self.pelvis[j]
        v = (1 - u) * self.vertices[i, self.order] + u * self.vertices[j, self.order]
        v = (v - center - self.offset) @ self.rotation
        m.mesh_vert[self.vert] = v
        a, b, c = v[self.faces].transpose(1, 0, 2)
        normals = np.cross(b - a, c - a)
        accum = np.stack(
            [
                np.bincount(
                    self.face_normals,
                    weights=np.repeat(col, 3),
                    minlength=self.norm.stop - self.norm.start,
                )
                for col in normals.T
            ],
            axis=1,
        )
        m.mesh_normal[self.norm] = accum / np.maximum(
            np.linalg.norm(accum, axis=1, keepdims=True), 1e-10
        )
        d.mocap_pos[self.person] = center
        p = self.base_qpos
        d.qpos[p : p + 2] = (1 - u) * self.chair_xy[i] + u * self.chair_xy[j]
        d.qpos[p + 2] = 0  # wheel contact plane of the original chair
        half = 0.5 * ((1 - u) * self.yaw[i] + u * self.yaw[j])
        d.qpos[p + 3 : p + 7] = [np.cos(half), 0, 0, np.sin(half)]
        d.qpos[self.wheel_address] = (1 - u) * self.wheel_angles[
            i
        ] + u * self.wheel_angles[j]
        mj.mj_forward(m, d)

    def camera(self, cam):
        cam.type = mj.mjtCamera.mjCAMERA_FIXED
        cam.fixedcamid = self.model.camera("video").id


def render(ep, path):
    width, height = 960, 540
    cmd = [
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
        str(ep.rate),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-threads",
        "4",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "18",
        "-movflags",
        "+faststart",
        str(path),
    ]
    with (
        mj.Renderer(ep.model, width=width, height=height) as renderer,
        subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc,
    ):
        for i in range(len(ep.vertices)):
            ep.set_time(i / ep.rate)
            mj.mjr_uploadMesh(ep.model, renderer._mjr_context, ep.mesh_id)
            renderer.update_scene(ep.data, camera="video")
            proc.stdin.write(renderer.render().tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Video encoder failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", type=Path)
    args = parser.parse_args()
    episode = Episode()
    if args.render:
        render(episode, args.render)
    else:
        import mujoco.viewer

        with mujoco.viewer.launch_passive(episode.model, episode.data) as viewer:
            episode.camera(viewer.cam)
            start = time.perf_counter()
            while viewer.is_running():
                t = (time.perf_counter() - start) % (
                    len(episode.vertices) / episode.rate
                )
                with viewer.lock():
                    episode.set_time(t)
                viewer.update_mesh(episode.mesh_id)
                viewer.sync()
                time.sleep(1 / 60)
