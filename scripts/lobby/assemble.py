"""Build the calibrated lobby with the original articulated chair and package its dependencies."""

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from bin_fit import fit_bin
from geometry import C, M, R, corn, f, pp
from surface import build_surface

COLLIDERS = [
    ("near_left_pillar", [-2.61, 6.99, 0], [-2.29, 7.43, 3.55]),
    ("far_left_pillar", [-2.57, 15.86, 0], [-2.15, 16.34, 3.55]),
    ("right_near_pillar", [2.88, 7.13, 0], [3.23, 7.66, 3.55]),
    ("right_middle_pillar", [2.72, 11.65, 0], [3.15, 12.3, 3.55]),
    ("right_far_pillar", [2.75, 15.32, 0], [3.14, 15.94, 3.55]),
    ("near_left_wall", [-3.49, 5.87, 0], [-3.3, 7.52, 3.55]),
    ("end_notice_wall", [-3.21, 27.06, 0], [3.3, 27.25, 3.6]),
    ("right_recess_back", [4.56, 7.35, 0], [4.75, 22.5, 3.55]),
]


def vec(x):
    return " ".join(f"{v:.9g}" for v in x)


def build_world(root, bin_center, bin_size):
    root.set("model", "Video reconstruction - lobby and office chair")
    asset = root.find("asset")
    world = root.find("worldbody")
    add = ET.SubElement
    visual = add(root, "visual")
    add(
        visual,
        "global",
        cameraid="0",
        offwidth="1920",
        offheight="1080",
        azimuth="129",
        elevation="-15",
    )
    add(visual, "map", znear=".01", zfar="90", fogstart="80", fogend="90")
    add(visual, "quality", shadowsize="2048", offsamples="2")
    add(
        visual,
        "headlight",
        ambient=".31 .31 .31",
        diffuse=".27 .27 .27",
        specular=".04 .04 .04",
    )
    add(root, "statistic", center=".8 0 .65", extent="3")
    world.find("light").attrib.update(
        pos="1 -1.2 3.2",
        dir="-.2 .4 -1",
        directional="false",
        cutoff="79",
        specular=".22 .21 .20",
        diffuse=".76 .73 .67",
        attenuation="1 0 .045",
    )
    world.find("geom[@name='floor']").attrib.update(size="0 0 .1", rgba=".39 .31 .23 1")
    horizontal = R @ np.array([(0.5625 - pp[0]) / f, 0, 1])
    horizontal[2] = 0
    horizontal /= np.linalg.norm(horizontal)
    right = np.array([horizontal[1], -horizontal[0], 0])
    up = np.array([0.0, 0.0, 1.0])
    origin = np.array([*C[:2], 0.0])
    collision = {
        "group": "3",
        "rgba": "0 0 0 0",
        "contype": "1",
        "conaffinity": "2",
        "friction": ".8 .003 .0002",
    }
    stairs = [
        (
            f"stair_{i + 1:02}",
            [-4.35, 12.85 - (i + 1) * 0.28, 0],
            [-2.80, 12.85 - i * 0.28, (i + 1) * 0.167],
        )
        for i in range(16)
    ]
    for name, low, high in COLLIDERS + stairs:
        lo, hi = np.array(low), np.array(high)
        center = origin + (lo + hi) / 2 @ np.stack([right, horizontal, up])
        add(
            world,
            "geom",
            name=name,
            type="box",
            pos=vec(center),
            size=vec((hi - lo) / 2),
            euler=vec([0, 0, np.arctan2(right[1], right[0])]),
            **collision,
        )
    add(
        world,
        "geom",
        name="litter_bin_collision",
        type="cylinder",
        pos=vec(bin_center),
        size=vec(bin_size),
        **collision,
    )
    for name, eye in [("video", C), ("offset", C + 0.34 * right + 0.19 * horizontal)]:
        add(
            world,
            "camera",
            name=name,
            pos=vec(eye),
            xyaxes=vec(np.r_[M[:3, 0], M[:3, 1]]),
            sensorsize="1 .5625",
            resolution="1280 720",
            focal=vec([f, f]),
            principal=vec(corn[:, :2].mean(0) * [1, -1]),
        )
    for name, texture, rgba, emission in [
        ("lobby", "video_color.png", ".24 .24 .24 1", "3.64"),
        ("litter_bin", "bin_colors.png", ".9 .9 .9 1", ".3"),
    ]:
        add(asset, "texture", name=name + "_image", type="2d", file="room/" + texture)
        add(
            asset,
            "material",
            name=name + "_material",
            texture=name + "_image",
            rgba=rgba,
            emission=emission,
            specular="0",
        )
    for name, filename, material in [
        ("lobby_scan", "lobby_scan.obj", "lobby"),
        ("occluded_edges", "edge_fill.obj", "lobby"),
        ("litter_bin", "bin.obj", "litter_bin"),
    ]:
        add(
            asset, "mesh", name=name + "_mesh", file="room/" + filename, inertia="shell"
        )
        add(
            world,
            "geom",
            name=name,
            type="mesh",
            mesh=name + "_mesh",
            material=material + "_material",
            contype="0",
            conaffinity="0",
            density="0",
            group="1",
        )


def main(chair, video):
    scene = Path.cwd()
    work = scene / "work"
    folder = scene / "mujoco"
    assets = folder / "room"
    assets.mkdir(parents=True, exist_ok=True)
    center, size, iou = fit_bin(work, assets)
    stats = build_surface(scene, work, assets)
    with ZipFile(chair) as source:
        root = ET.fromstring(source.read("asset.xml"))
        chair_body = root.find("worldbody/body[@name='base']")
        if chair_body is None:
            raise ValueError("Expected an office-chair MJCF with a base body")
        before = ET.tostring(chair_body)
        files = [e.get("file") for e in root.find("asset") if "file" in e.attrib]
        for name in files:
            target = (folder / name).resolve()
            if not target.is_relative_to(folder):
                raise ValueError(f"Invalid chair asset path: {name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(source.read(name))
        build_world(root, center, size)
        if before != ET.tostring(root.find("worldbody/body[@name='base']")):
            raise ValueError("Chair body changed during export")
        ET.ElementTree(root).write(
            folder / "scene.xml", encoding="utf-8", xml_declaration=True
        )
        (folder / "README.txt").write_text(
            f"视频来源：{video.name}\n解压后运行 python -m mujoco.viewer --mjcf scene.xml\n固定机位大厅，深度由单目估计和重投影视角辅助重建。尺寸为近似值。\n",
            encoding="utf-8",
        )
        temp = scene / "lobby_mjcf.partial.zip"
        with ZipFile(temp, "w", ZIP_DEFLATED, compresslevel=6) as archive:
            for file in sorted(folder.rglob("*")):
                if file.is_file():
                    archive.write(file, file.relative_to(folder))
        with ZipFile(temp) as archive:
            if any(archive.read(name) != source.read(name) for name in files):
                raise ValueError("Chair resource mismatch")
        temp.replace(scene / "lobby_mjcf.zip")
    print(
        json.dumps(
            {"fusion": stats, "bin_iou": iou, "chair_resources": len(files)}, indent=2
        )
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
