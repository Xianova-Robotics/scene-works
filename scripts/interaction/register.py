"""Register fixed-camera FlowHMR and the upright office chair to the lobby's metric floor."""

import json
import shutil
import sys
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import cv2
import numpy as np
import torch
import trimesh
from flowhmr.core.bodymodels.smpl_skeleton import SMPLMesh
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lobby"))
from geometry import C, R, f, pp


def project(points, K):
    if (points[..., 2] <= 0).any():
        raise ValueError("Geometry lies behind the calibrated camera")
    return points[..., :2] / points[..., 2:] * K.diagonal()[:2] + K[:2, 2]


def transform(rt, points):
    return points @ rt[:3, :3].T + rt[:3, 3]


def unpack(scene, asset, folder):
    with ZipFile(scene) as bundle, ZipFile(asset) as source:
        original = ET.fromstring(source.read("asset.xml"))
        root = ET.fromstring(bundle.read("scene.xml"))

        def chair_xml(node):
            copy = ET.fromstring(ET.tostring(node))
            ET.indent(copy)
            return ET.tostring(copy).strip()

        selector = "worldbody/body[@name='base']"
        if chair_xml(original.find(selector)) != chair_xml(root.find(selector)):
            raise ValueError("Chair articulation differs from the supplied asset")
        for resource in original.find("asset"):
            name = resource.get("file")
            if name and bundle.read(name) != source.read(name):
                raise ValueError(f"Chair resource mismatch: {name}")
        for name in bundle.namelist():
            if not (folder / name).resolve().is_relative_to(folder.resolve()):
                raise ValueError("Invalid scene archive path")
        bundle.extractall(folder)
    return root


def fit_body(d, K):
    model = (
        SMPLMesh(max_shape=16).eval().to("cuda" if torch.cuda.is_available() else "cpu")
    )
    device = model.v_template.device
    shape = torch.as_tensor(d["betas"], device=device)
    poses, trans = d["poses_scene"], d["trans_scene"]
    meshes = []
    with torch.no_grad():
        for i in range(0, len(poses), 24):
            params = {
                "poses": torch.as_tensor(poses[i : i + 24], device=device),
                "trans": torch.as_tensor(trans[i : i + 24], device=device),
                "shapes": shape,
            }
            meshes.extend(model(params)["vertices"].cpu().numpy())
    rest = (
        (model.j_template + torch.einsum("jdb,b->jd", model.j_shapedirs, shape[0]))[0]
        .cpu()
        .numpy()
    )
    camera = d["scene_to_camera"]
    vertices = np.empty_like(meshes)
    rotations, offsets = [], []
    sample = np.arange(0, vertices.shape[1], 57)
    Kflow = d["observation_K"].astype(float)
    # Recover a rigid pose with the lobby intrinsics, keeping the SMPL-H limbs rigid.
    for i, mesh in enumerate(meshes):
        original_cam = transform(camera[i], mesh[sample]).astype(float)
        uv = project(original_cam, Kflow)
        ok, rv, tv = cv2.solvePnP(
            original_cam, uv, K, None, flags=cv2.SOLVEPNP_ITERATIVE
        )
        if not ok:
            raise ValueError(f"Human camera registration failed at frame {i}")
        correction = cv2.Rodrigues(rv)[0]
        rot = R @ correction @ camera[i, :3, :3]
        shift = R @ (correction @ camera[i, :3, 3] + tv.ravel())
        vertices[i] = mesh @ rot.T + shift
        rotations.append(rot)
        offsets.append(shift)
    # The clip shows walking on the lobby floor. Use one common metric body scale.
    bottoms = vertices[:, :, 2].min(axis=1)
    scale = -C[2] / np.median(bottoms)
    if not 0.5 < scale < 2:
        raise ValueError(f"Implausible scale from foot support: {scale}")
    offsets = scale * np.asarray(offsets) + C
    vertices *= scale
    vertices += C
    # Correct the remaining framewise support drift, including during the push.
    dz = -vertices[:, :, 2].min(axis=1)
    vertices[:, :, 2] += dz[:, None]
    offsets[:, 2] += dz
    rotations = np.asarray(rotations)
    pelvis = scale * np.einsum("tij,tj->ti", rotations, trans + rest) + offsets
    errors = []
    for i, mesh in enumerate(meshes):
        old = project(transform(camera[i], mesh[sample]), Kflow)
        new = project((vertices[i, sample] - C) @ R, K)
        errors.extend(np.linalg.norm(new - old, axis=1))
    room_poses = poses.copy()
    room_poses[:, 0] = (
        Rotation.from_matrix(rotations) * Rotation.from_rotvec(poses[:, 0])
    ).as_rotvec()
    trans_room = (
        pelvis / scale - rest
    )  # room vertices = scale * SMPLMesh(poses_room, trans_room, betas)
    with torch.no_grad():
        ids = np.unique(np.linspace(0, len(poses) - 1, 5).astype(int))
        check = model(
            {
                "poses": torch.as_tensor(room_poses[ids], device=device),
                "shapes": shape,
                "trans": torch.as_tensor(
                    trans_room[ids], dtype=shape.dtype, device=device
                ),
            }
        )
        np.testing.assert_allclose(
            check["vertices"].cpu().numpy() * scale, vertices[ids], atol=3e-5
        )
    metrics = {
        "body_scale": scale,
        "foot_vertical_correction_p95_m": np.percentile(abs(dz), 95),
        "flow_to_room_reprojection_px_p50_p95": np.percentile(
            errors, [50, 95]
        ).tolist(),
    }
    return (
        vertices,
        pelvis,
        model.faces,
        rotations,
        offsets,
        scale,
        room_poses,
        trans_room,
        metrics,
    )


def chair_surface(root, folder):
    """Sample the visual geometry in the source asset's neutral joint configuration."""
    meshes = {m.get("name"): m.get("file") for m in root.find("asset").findall("mesh")}
    points = []
    rng = np.random.default_rng(23)
    base = root.find("worldbody/body[@name='base']")
    for node in base.iter("body"):
        if node is not base and any(
            k in node.attrib
            for k in ("pos", "quat", "euler", "axisangle", "xyaxes", "zaxis")
        ):
            raise ValueError(
                "This chair adapter expects child meshes expressed in the base frame"
            )
    for g in base.iter("geom"):
        if g.get("group") == "2" and g.get("mesh"):
            mesh = trimesh.load(
                folder / meshes[g.get("mesh")], force="mesh", process=False
            )
            sampled, _ = trimesh.sample.sample_surface(
                mesh, max(100, int(mesh.area * 2300)), seed=rng
            )
            points.append(sampled)
    return np.vstack(points)


def fit_chair(d, source, tracks, K, asset_points, rotations, offsets, scale):
    ids = source["selected_ids"][source["labels"] == "chair"]
    if len(ids) != 1:
        raise ValueError(f"Expected one tracked chair, found {ids}")
    chair = ids[0]
    (row,) = np.flatnonzero(tracks["track_id"] == chair)
    xyz, ranges = source["xyz_scene"], source["offsets"]
    frame_data = {
        t: xyz[ranges[i] : ranges[i + 1]]
        for i, t in enumerate(source["frame"])
        if source["track_id"][i] == chair
    }
    times = d["video_frame_30fps"]
    flags = tracks["registration_valid"][row]
    keyframes = []
    poses = []
    errors = []
    distances = []
    # Extreme points of the projected wheels, seat and back constrain the asset at fixed size.
    angles = np.arange(12) * np.pi / 6
    directions = np.stack([np.cos(angles), np.sin(angles)])
    sample = asset_points[::3]
    back = cKDTree(
        asset_points[asset_points[:, 2] > np.quantile(asset_points[:, 2], 0.6)]
    )
    kflow = d["observation_K"]
    contact_id, weights, anchors = (
        d["contact_object_index"],
        d["contact_weights"],
        d["object_anchors"],
    )
    cams = d["scene_to_camera"]

    def back_edges(pixels):
        ymin, ymax = np.percentile(pixels[:, 1], [0.3, 99.7])
        fraction = (pixels[:, 1] - ymin) / (ymax - ymin)
        upper = pixels[(fraction > 0.04) & (fraction < 0.30), 0]
        return np.percentile(upper, [2, 50, 98])

    def residual(pose, observed, target_top, hands):
        x, y, a = pose
        ca, sa = np.cos(a), np.sin(a)
        rot = np.array([[ca, -sa], [sa, ca]])
        world = sample.copy()
        world[:, :2] = sample[:, :2] @ rot.T + [x, y]
        pixels = project((world - C) @ R, K)
        outline = (pixels @ directions).max(axis=0) - observed
        upper = back_edges(pixels)
        loc = hands.copy()
        loc[:, :2] = (hands[:, :2] - [x, y]) @ rot
        gap = back.query(loc)[0] if len(loc) else np.empty(0)
        return np.r_[outline, 1.6 * (upper - target_top), gap * 450]

    for i, t in enumerate(times):
        if i % 4 and i != len(times) - 1:
            continue
        index = int(t - tracks["start_frame"])
        if not (0 <= index < len(flags) and flags[index] and t in frame_data):
            continue
        uv = project(transform(cams[i], frame_data[t]), kflow)
        observed = np.percentile(uv @ directions, 99.6, axis=0)
        # Upper silhouette disambiguates the orientation of the chair back.
        target_top = back_edges(uv)
        bottom_uv = [np.median(uv[:, 0]), np.percentile(uv[:, 1], 99), 1.0]
        ray = R @ np.linalg.solve(K, bottom_uv)
        guess = (C - C[2] / ray[2] * ray)[:2]
        active = (contact_id[i] == chair) & (weights[i] > 0.25)
        # Active FlowHMR contact sites live in that frame's camera coordinates.
        local = (anchors[i][active] - cams[i, :3, 3]) @ cams[i, :3, :3]
        hands = scale * (local @ rotations[i].T) + offsets[i]
        if poses:
            angles0 = [poses[-1][2]]
        else:
            angles0 = np.linspace(-np.pi, np.pi, 8, endpoint=False)
        fits = [
            least_squares(
                residual,
                [*guess, a],
                args=(observed, target_top, hands),
                diff_step=0.0005,
                loss="soft_l1",
                f_scale=12,
                max_nfev=55,
            )
            for a in angles0
        ]
        best = min(fits, key=lambda fit: fit.cost)
        keyframes.append(i)
        poses.append(best.x)
    keyframes = np.asarray(keyframes)
    if (
        len(keyframes) < 2
        or keyframes[0] > 4
        or keyframes[-1] < len(times) - 5
        or np.diff(keyframes).max() > 16
    ):
        raise ValueError(
            "Insufficient chair observations to register the complete push"
        )
    poses = np.asarray(poses)
    poses[:, 2] = np.unwrap(poses[:, 2])
    # Light temporal regularization of silhouette estimates. Interpolate on absolute frame times.
    smooth = gaussian_filter1d(poses, 0.85, axis=0, mode="nearest")
    fitted = np.column_stack(
        [np.interp(times, times[keyframes], col) for col in smooth.T]
    )
    for i in keyframes:
        x, y, a = fitted[i]
        ca, sa = np.cos(a), np.sin(a)
        rot = np.array([[ca, -sa], [sa, ca]])
        world = sample.copy()
        world[:, :2] = sample[:, :2] @ rot.T + [x, y]
        obs = project(transform(cams[i], frame_data[times[i]]), kflow)
        pred = project((world - C) @ R, K)
        errors.extend(
            abs(
                (pred @ directions).max(axis=0)
                - np.percentile(obs @ directions, 99.6, axis=0)
            )
        )
        active = (contact_id[i] == chair) & (weights[i] > 0.25)
        local = (anchors[i][active] - cams[i, :3, 3]) @ cams[i, :3, :3]
        world_hand = scale * (local @ rotations[i].T) + offsets[i]
        world_hand[:, :2] = (world_hand[:, :2] - [x, y]) @ rot
        distances.extend(back.query(world_hand)[0])
    return fitted, {
        "chair_fit_keyframes": len(keyframes),
        "chair_outline_px_p50_p95": np.percentile(errors, [50, 95]).tolist(),
        "contact_to_upper_surface_m_p50_p95": np.percentile(
            distances, [50, 95]
        ).tolist()
        if distances
        else None,
    }


def main(video, asset, scene, motion, out):
    root = unpack(scene, asset, out / "mujoco")
    cap = cv2.VideoCapture(str(video))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    src_rate = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    if width <= 0 or width * 9 != height * 16:
        raise ValueError("Expected a 16:9 lobby video")
    K = np.array(
        [[width * f, 0, width * pp[0]], [0, width * f, width * pp[1]], [0, 0, 1.0]]
    )
    with np.load(motion / "flowhmr_latest.npz") as d:
        times = d["video_frame_30fps"]
        rate = float(d["mocap_framerate"])
        if (
            not np.array_equal(times, np.arange(len(times)))
            or abs(len(times) / rate - frames / src_rate) > 1 / rate
        ):
            raise ValueError(
                "FlowHMR track must cover the original clip on the 30 Hz timebase"
            )
        vertices, pelvis, faces, rots, offsets, scale, poses, trans, metrics = fit_body(
            d, K
        )
        with (
            np.load(motion / "interaction_surfaces.npz") as source,
            np.load(motion / "object_poses.npz") as tracks,
        ):
            chair, fit = fit_chair(
                d,
                source,
                tracks,
                K,
                chair_surface(root, out / "mujoco"),
                rots,
                offsets,
                scale,
            )
        metrics.update(fit)
        np.savez_compressed(
            out / "smplh_room.npz",
            poses=poses,
            trans=trans,
            betas=d["betas"],
            body_scale=scale,
            timestamp_s=times / rate,
            world_rotation_from_flow=rots,
            world_offset_m=offsets,
        )
    np.savez_compressed(
        out / "motion.npz",
        vertices=vertices,
        pelvis=pelvis,
        chair_xy=chair[:, :2],
        chair_yaw=chair[:, 2],
        fps=rate,
        timestamp_s=times / rate,
        source_fps=src_rate,
    )
    with (out / "mujoco/person.obj").open("w") as obj:
        np.savetxt(obj, vertices[0] - pelvis[0], fmt="v %.8f %.8f %.8f")
        np.savetxt(obj, faces + 1, fmt="f %d %d %d")
    ET.SubElement(
        root.find("asset"),
        "mesh",
        name="episode_person_mesh",
        file="person.obj",
        inertia="shell",
        smoothnormal="true",
    )
    person = ET.SubElement(
        root.find("worldbody"), "body", name="episode_person", mocap="true"
    )
    ET.SubElement(
        person,
        "geom",
        name="person_visual",
        type="mesh",
        mesh="episode_person_mesh",
        rgba=".12 .65 .57 1",
        group="1",
        contype="0",
        conaffinity="0",
    )
    ET.ElementTree(root).write(
        out / "mujoco/scene_human.xml", encoding="utf-8", xml_declaration=True
    )
    shutil.copyfile(Path(__file__).with_name("push_replay.py"), out / "replay.py")
    (out / "registration.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
