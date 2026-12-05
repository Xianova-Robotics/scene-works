import cv2
import numpy as np
import open3d as o3
import trimesh
from geometry import REFERENCE, C, R, camera, f, pp, read_image, save_image
from scipy.optimize import minimize_scalar
from scipy.spatial import cKDTree


def fit_bin(work, assets):
    mesh = trimesh.load(work / "bin.glb", force="mesh")
    source_vertices = np.asarray(mesh.vertices)
    triangles = o3.geometry.TriangleMesh(
        o3.utility.Vector3dVector(source_vertices),
        o3.utility.Vector3iVector(np.int32(mesh.faces)),
    )
    simplified = triangles.simplify_quadric_decimation(7200)
    vertices = np.asarray(simplified.vertices)
    faces = np.asarray(simplified.triangles)
    colors = mesh.visual.vertex_colors[cKDTree(source_vertices).query(vertices)[1], :3]
    mask = (
        cv2.resize(
            read_image(work / "bin_mask.png", cv2.IMREAD_GRAYSCALE),
            REFERENCE,
            interpolation=cv2.INTER_NEAREST,
        )
        > 0
    )
    yy, xx = np.where(mask)
    x0, x1 = xx.min() - 12, xx.max() + 13
    y0, y1 = yy.min() - 12, yy.max() + 13
    target = mask[y0:y1, x0:x1]
    # The stand's ground-contact ring has a near and a far edge.
    ray = camera(*REFERENCE)[281, 124] @ R.T
    base = C - ray * C[2] / ray[2]
    right = R[:, 0].copy()
    right[2] = 0
    right /= np.linalg.norm(right)
    forward = np.cross([0, 0, 1], right)

    def project(points):
        relative = (points - C) @ R
        return (relative[:, :2] / relative[:, 2:] * f + pp) * REFERENCE[0] - 0.5

    best_score = -1
    for angle in np.deg2rad(np.arange(0, 360, 12)):
        x = vertices[:, 0] * np.cos(angle) + vertices[:, 2] * np.sin(angle)
        y = vertices[:, 0] * np.sin(angle) - vertices[:, 2] * np.cos(angle)
        oriented = x[:, None] * right + y[:, None] * forward
        oriented[:, 2] = vertices[:, 1] - vertices[:, 1].min()
        scale = minimize_scalar(
            lambda s, oriented=oriented: (
                (project(base + s * oriented)[:, 1].min() - yy.min()) ** 2
            ),
            bounds=(0.55, 1.4),
            method="bounded",
        ).x
        points = base + scale * oriented
        pix = project(points)
        center_error = (xx.max() + xx.min() - pix[:, 0].min() - pix[:, 0].max()) / 2
        points += right * (center_error * ((base - C) @ R)[2] / (REFERENCE[0] * f))
        polygons = np.rint(project(points)).astype("int32") - [x0, y0]
        silhouette = np.zeros(target.shape, "uint8")
        for tri in polygons[faces]:
            cv2.fillConvexPoly(silhouette, tri.astype("int32"), 1)
        score = (
            np.logical_and(silhouette, target).sum()
            / np.logical_or(silhouette, target).sum()
        )
        if score > best_score:
            best_score, placed = score, points
    if best_score < 0.4:
        raise ValueError(f"Poor bin registration: silhouette IoU {best_score:.3f}")
    rgb = (colors[faces].mean(1) / 16).astype(int)
    palette_id = rgb @ np.array([256, 16, 1])
    ids = np.arange(4096)
    palette = (
        (np.stack([ids // 256, (ids // 16) % 16, ids % 16], 1) * 16 + 8)
        .astype("uint8")
        .reshape(64, 64, 3)
    )
    save_image(
        assets / "bin_colors.png",
        cv2.resize(palette[:, :, ::-1], (512, 512), interpolation=cv2.INTER_NEAREST),
    )
    with (assets / "bin.obj").open("w") as stream:
        np.savetxt(stream, placed, fmt="v %.6f %.6f %.6f")
        np.savetxt(
            stream,
            np.stack([(ids % 64 + 0.5) / 64, 1 - (ids // 64 + 0.5) / 64], 1),
            fmt="vt %.6f %.6f",
        )
        for face, color in zip(faces + 1, palette_id + 1):
            stream.write("f " + " ".join(f"{i}/{color}" for i in face) + "\n")
    low, high = placed.min(0), placed.max(0)
    center = (low + high) / 2
    radius = np.linalg.norm(placed[:, :2] - center[:2], axis=1).max()
    return center, [radius, (high[2] - low[2]) / 2], float(best_score)
