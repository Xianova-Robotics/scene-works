"""Register the MAtCha mesh to the ground plane and export its visible surface."""

import json

import cv2
import numpy as np
import open3d as o3
from geometry import (
    REFERENCE,
    C,
    R,
    camera,
    fit_inverse_depth,
    floor_mask,
    ray_grid,
    read_image,
    save_image,
)
from plyfile import PlyData
from scipy.ndimage import median_filter


def mesh_depth(scene):
    raw = PlyData.read(
        scene / "tetra_meshes/tetra_mesh_binary_search_7.ply",
        known_list_len={"face": {"vertex_indices": 3}},
    )
    v = np.stack([raw["vertex"][k] for k in "xyz"], 1).astype("f")
    triangles = np.ascontiguousarray(raw["face"]["vertex_indices"], dtype=np.uint32)
    rayscene = o3.t.geometry.RaycastingScene(nthreads=8)
    rayscene.add_triangles(o3.core.Tensor(v), o3.core.Tensor(triangles))
    cams = json.loads((scene / "free_gaussians/cameras.json").read_text())
    cam = next(c for c in cams if c["img_name"] == "v00")
    W, H = REFERENCE
    y, x = np.indices((H, W), dtype="f")
    rays = (
        np.stack(
            [
                (x + 0.5 - W / 2) / (W * cam["fx"] / cam["width"]),
                (y + 0.5 - H / 2) / (H * cam["fy"] / cam["height"]),
                np.ones_like(x),
            ],
            -1,
        )
        @ np.array(cam["rotation"]).T
    )
    bundle = np.concatenate(
        [np.broadcast_to(cam["position"], rays.shape), rays], axis=-1
    ).astype("f")
    return rayscene.cast_rays(o3.core.Tensor(bundle), nthreads=8)["t_hit"].numpy()


def fuse(scene, work):
    W, H = REFERENCE
    prior = cv2.resize(
        np.load(work / "metric.npy"), REFERENCE, interpolation=cv2.INTER_AREA
    )
    surface = prior.copy()
    ground = -(camera(W, H) @ R.T)[:, :, 2] / C[2]
    mask = floor_mask(W, H)
    train = cv2.erode(mask.astype("u1"), np.ones((19, 19), "u1")).astype(bool) & (
        ground > 0.045
    )
    stats = {}
    with np.load(scene / "mast3r_sfm/charts_data.npz") as charts:
        center_chart = charts["depths"][0]
    for name, depth, weight in [
        ("chart", center_chart, 0.65),
        ("tetra", mesh_depth(scene), 0.80),
    ]:
        dep = cv2.resize(depth, REFERENCE, interpolation=cv2.INTER_NEAREST)
        valid = np.isfinite(dep) & (dep > 0)
        inv = np.divide(1.0, dep, out=np.zeros_like(dep), where=valid)
        pred, quality = fit_inverse_depth(inv, ground, train & valid)
        good = valid & (pred > 1 / 36) & (pred < 1 / 1.8)
        good &= np.abs(np.log(np.clip(pred, 1 / 36, 1 / 1.8) * prior)) < 0.46
        mix = weight * np.clip((quality - 0.25) / 0.55, 0, 1) * good
        surface = (
            1 / ((1 - mix) / surface + mix * np.clip(pred, 1 / 36, 1 / 1.8))
        ).astype("f")
        stats[name] = {
            "floor_correlation": quality,
            "fraction_used": float((mix > 0).mean()),
        }
    if stats["tetra"]["fraction_used"] < 0.1:
        raise ValueError(f"Unusable extracted mesh: {stats}")
    surface = median_filter(surface, 3)
    surface[mask] = 1 / ground[mask]
    return surface, stats


def grid_faces(shape):
    h, w = shape
    ids = np.arange(h * w).reshape(shape)[:-1, :-1].ravel()
    return np.vstack(
        [
            np.stack([ids, ids + w + 1, ids + 1], 1),
            np.stack([ids, ids + w, ids + w + 1], 1),
        ]
    )


def write_mesh(path, vertices, uv, faces):
    if not np.isfinite(vertices).all():
        raise ValueError(f"Invalid geometry: {path}")
    with path.open("w") as obj:
        np.savetxt(obj, vertices.reshape(-1, 3), fmt="v %.6f %.6f %.6f")
        np.savetxt(obj, uv.reshape(-1, 2), fmt="vt %.7f %.7f")
        np.savetxt(obj, np.repeat(faces + 1, 2, axis=1), fmt="f %d/%d %d/%d %d/%d")


def build_surface(scene, work, assets):
    surface, stats = fuse(scene, work)
    color = read_image(work / "background.jpg")
    mask = read_image(work / "bin_mask.png", cv2.IMREAD_GRAYSCALE)
    hull = cv2.convexHull(np.argwhere(mask > 0)[:, ::-1].astype("i"))
    cv2.fillConvexPoly(mask, hull, 255)
    mask = cv2.dilate(mask, np.ones((9, 9), "u1"))
    width, height = REFERENCE
    mask = (cv2.resize(mask, REFERENCE) > 0).astype("u1")
    filled = cv2.inpaint(cv2.resize(color, REFERENCE), mask, 7, cv2.INPAINT_TELEA)
    size = (color.shape[1], color.shape[0])
    alpha = cv2.resize(cv2.GaussianBlur(mask.astype("f"), (0, 0), 1.4), size)[
        :, :, None
    ]
    save_image(
        assets / "video_color.png",
        np.uint8(color * (1 - alpha) + cv2.resize(filled, size) * alpha),
    )
    surface = cv2.inpaint(surface, mask, 7, cv2.INPAINT_NS)
    gx, gy = np.meshgrid(
        np.linspace(-0.5, width - 0.5, 385, dtype="f"),
        np.linspace(-0.5, height - 0.5, 217, dtype="f"),
    )
    z = cv2.remap(surface, gx, gy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    uv = np.stack([(gx + 0.5) / width, 1 - (gy + 0.5) / height], -1)
    dirs = ray_grid(gx, gy, width) @ R.T
    # Clamp distance along the ray, preserving the source projection at floor contacts.
    ground_limit = (C[2] - 0.0018) / np.maximum(-dirs[:, :, 2], 1e-8)
    points = C + dirs * np.minimum(z, ground_limit)[:, :, None]
    faces = grid_faces(z.shape)
    tz = z.ravel()[faces]
    keep = np.ptp(tz, axis=1) < (0.11 + 0.065 * tz.mean(1))
    edges = faces[~keep]
    edge_dirs = dirs.reshape(-1, 3)[edges]
    depths = np.minimum(tz[~keep].max(1)[:, None] * 1.012, ground_limit.ravel()[edges])
    edge_points = C + edge_dirs * depths[:, :, None]
    write_mesh(
        assets / "lobby_scan.obj",
        np.vstack([points.reshape(-1, 3), edge_points.reshape(-1, 3)]),
        np.vstack([uv.reshape(-1, 2), uv.reshape(-1, 2)[edges.ravel()]]),
        np.vstack([faces[keep], np.arange(edges.size).reshape(-1, 3) + z.size]),
    )
    # The far layer fills narrow disocclusions on camera movement.
    ys, xs = np.mgrid[-24 : height + 28 : 5, -36 : width + 41 : 5].astype("f")
    sx = np.clip(xs, 0, width - 1).astype("i")
    sy = np.clip(ys, 0, height - 1).astype("i")
    dz = surface[sy, sx].copy()
    tx = sx.copy()
    ty = sy.copy()
    for radius in (5, 12, 23):
        for ax, ay in [
            (1, 0),
            (-1, 0),
            (0, 1),
            (0, -1),
            (1, 1),
            (-1, 1),
            (-1, -1),
            (1, -1),
        ]:
            x = np.clip(sx + ax * radius, 0, width - 1)
            y = np.clip(sy + ay * radius, 0, height - 1)
            far = surface[y, x] > dz * 1.044
            dz[far] = surface[y[far], x[far]]
            tx[far] = x[far]
            ty[far] = y[far]
    back = C + (ray_grid(xs, ys, width) @ R.T) * (dz * 1.065 + 0.1)[:, :, None]
    write_mesh(
        assets / "edge_fill.obj",
        back,
        np.stack([(tx + 0.5) / width, 1 - (ty + 0.5) / height], -1),
        grid_faces(xs.shape),
    )
    return stats
