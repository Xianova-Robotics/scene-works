"""Fuse multiview-supported MAtCha background patches into the registered EP21 physics scene."""

import io
import json
import sys
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]


def main(sfm, stage, asset, hands):
    work = ROOT / ".runtime/ep21"
    registration = json.loads((work / "registration.json").read_text())
    A, b = np.array(registration["A"]), np.array(registration["b"])
    b += [0, 0, json.loads((work / "layout.json").read_text())["table_height"]]
    cameras = json.loads((sfm / "cameras.json").read_text())
    with np.load(stage / "charts_data.npz") as charts:
        pts = charts["pts"] / charts["scale_factor"]
    with np.load(hands) as data:
        boxes = data["boxes_xyxy_conf"]
    names = [Path(p).name for p in cameras["filepaths"]]
    if len(names) != len(pts):
        raise ValueError("Chart and camera counts differ")
    n, h, w, _ = pts.shape
    stride = 5
    yy, xx = np.mgrid[:h:stride, :w:stride]
    frames, colors, masks, images = [], [], [], []
    for i, name in enumerate(names):
        t = int(Path(name).stem[1:])
        image = cv2.resize(cv2.imread(str(sfm / "images" / name)), (w, h))
        cloud = pts[i, ::stride, ::stride] @ A.T + b
        camera = A @ np.asarray(cameras["cams2world"][i])[:3, 3] + b
        depth = np.linalg.norm(cloud - camera, axis=-1)
        # The registered bundle already supplies the foreground furniture, trays and floor.
        # Reconstruct the observed background outside the interaction area only.
        behind = (
            (cloud[:, :, 1] > 0.56) | (cloud[:, :, 1] < -2.55) | (cloud[:, :, 0] > 0.95)
        )
        keep = (
            np.isfinite(cloud).all(-1)
            & behind
            & (depth > 1.25)
            & (depth < 4.0)
            & (cloud[:, :, 2] > 0.22)
            & (cloud[:, :, 2] < 2.5)
        )
        # Point-map rays use the centred 512 grid, original video is 352x256.
        src_x = (xx - w / 2) * 352 / w + 176
        src_y = (yy - h / 2) * 352 / w + 128
        for x1, y1, x2, y2, _ in boxes[t]:
            keep &= ~(
                (src_x > x1 - 8)
                & (src_x < x2 + 8)
                & (src_y > y1 - 8)
                & (src_y < y2 + 8)
            )
        frames.append(cloud)
        images.append(image)
        colors.append(image[::stride, ::stride].astype(float))
        masks.append(keep)
    # Accept a surface sample only when another view agrees in both position and colour.
    trees = [cKDTree(p[m]) for p, m in zip(frames, masks)]
    vertex_blocks, uv_blocks, face_blocks = [], [], []
    occupied = set()
    count = 0
    for i, (cloud, mask) in enumerate(zip(frames, masks)):
        p, color = cloud[mask], colors[i][mask]
        valid = np.zeros(len(p), bool)
        for j, tree in enumerate(trees):
            if i == j or tree.n == 0:
                continue
            distance, index = tree.query(p)
            delta = np.linalg.norm(color - colors[j][masks[j]][index], axis=1)
            valid |= (distance < 0.055) & (delta < 70.0)
        agree = np.zeros_like(mask)
        agree[mask] = valid
        indices = np.arange(mask.size).reshape(mask.shape)
        a, b0, c, d = (
            indices[:-1, :-1],
            indices[:-1, 1:],
            indices[1:, :-1],
            indices[1:, 1:],
        )
        tris = np.concatenate(
            [
                np.stack([a, c, b0], -1).reshape(-1, 3),
                np.stack([b0, c, d], -1).reshape(-1, 3),
            ]
        )
        tris = tris[agree.ravel()[tris].all(1)]
        coords = cloud.reshape(-1, 3)[tris]
        # Trim depth discontinuities and avoid adding duplicate triangles from later views.
        edges = coords - np.roll(coords, 1, axis=1)
        tris = tris[(np.linalg.norm(edges, axis=-1).max(1) < 0.16)]
        cells = np.floor(cloud.reshape(-1, 3)[tris].mean(1) / 0.035).astype(int)
        take = [tuple(cell) not in occupied for cell in cells]
        occupied.update(map(tuple, cells))
        tris = tris[np.asarray(take, dtype=bool)]
        if not tris.size:
            continue
        used, remap = np.unique(tris, return_inverse=True)
        vertex_blocks.append(cloud.reshape(-1, 3)[used])
        uv_blocks.append(
            np.column_stack(
                [
                    ((i % 4) * w + xx.ravel()[used] + 0.5) / (4 * w),
                    1 - ((i // 4) * h + yy.ravel()[used] + 0.5) / (((n + 3) // 4) * h),
                ]
            )
        )
        face_blocks.append(remap.reshape(-1, 3) + count + 1)
        count += len(used)
    if not face_blocks:
        raise ValueError("No multiview-supported static surface in the registered room")
    vertices, faces = np.vstack(vertex_blocks), np.vstack(face_blocks)
    obj = io.StringIO()
    np.savetxt(obj, vertices, fmt="v %.6f %.6f %.6f")
    np.savetxt(obj, np.vstack(uv_blocks), fmt="vt %.7f %.7f")
    for a, b0, c in faces:
        obj.write(f"f {a}/{a} {b0}/{b0} {c}/{c}\n")
    atlas = np.zeros((((n + 3) // 4) * h, 4 * w, 3), np.uint8)
    for i, im in enumerate(images):
        atlas[(i // 4) * h : (i // 4 + 1) * h, (i % 4) * w : (i % 4 + 1) * w] = im
    ok, encoded = cv2.imencode(".png", atlas)
    if not ok:
        raise OSError("Could not encode background atlas")
    with (
        ZipFile(asset) as source,
        ZipFile(stage / "ep21_scene.partial.zip", "w", ZIP_DEFLATED) as dest,
    ):
        scene = ET.fromstring(source.read("mujoco/scene.xml"))
        defs = scene.find("asset")
        ET.SubElement(
            defs,
            "mesh",
            name="matcha_background",
            file="matcha_background.obj",
            inertia="shell",
        )
        ET.SubElement(
            defs, "texture", type="2d", name="matcha_video", file="matcha_atlas.png"
        )
        ET.SubElement(
            defs, "material", name="matcha_rgb", texture="matcha_video", specular="0"
        )
        ET.SubElement(
            scene.find("worldbody"),
            "geom",
            name="matcha_static_background",
            type="mesh",
            mesh="matcha_background",
            material="matcha_rgb",
            contype="0",
            conaffinity="0",
            group="1",
        )
        for name in source.namelist():
            if name != "mujoco/scene.xml":
                dest.writestr(name, source.read(name))
        dest.writestr("mujoco/scene.xml", ET.tostring(scene, encoding="utf-8"))
        dest.writestr("mujoco/meshes/matcha_background.obj", obj.getvalue())
        dest.writestr("mujoco/textures/matcha_atlas.png", encoded.tobytes())
    (stage / "ep21_scene.partial.zip").replace(stage / "ep21_scene.zip")
    report = {
        "keyframes": [int(Path(name).stem[1:]) for name in names],
        "vertices": count,
        "triangles": len(faces),
        "bounds_m": [vertices.min(0).tolist(), vertices.max(0).tolist()],
    }
    (stage / "fusion.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
