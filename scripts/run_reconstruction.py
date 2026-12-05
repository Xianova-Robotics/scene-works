"""Run the EP21 ego or fixed-camera lobby interaction pipeline and export a MuJoCo replay."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
MESH = ROOT.parent / "mesh_reconstruction/mesh-creat"
CHAIR = MESH / "outputs/office-chair"
TRAY = ROOT / "outputs/ep21-tray-transfer"
FLOW = ROOT / ".runtime/FlowHMR"
PREVIEW = MESH / ".venv-mujoco-preview/bin/python"
EP21 = ROOT / "raw-data/Open-HumanWAM-50K/clips/02-ep21-tray-to-another-table.mp4"
PUSH = CHAIR / "office-chair-push-mocap-walk.mp4"
EP21_HASH = "5895d877f4ccaa78ce53eb0359762dbecf78db7eb18dd7887bffa747f71e8a3a"
PUSH_HASH = "5e48830c3f5ede936a70e0cad79735fb3a53d2812ff48a4b01a9f056ad15da7c"


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def ep21_landmarks(asset):
    """The metric registration depends on these support and grip sites, not the ZIP encoding."""
    with ZipFile(asset) as archive:
        root = ET.fromstring(archive.read("mujoco/scene.xml"))
    landmarks = []
    for name in (
        "pickup_table",
        "sorting_table",
        "return_rack",
        "tray_1",
        "tray_2",
        "tray_3",
    ):
        body = root.find(f"worldbody/body[@name='{name}']")
        if body is None:
            raise ValueError(f"Missing registered EP21 body {name} in {asset}")
        for node in [
            body,
            *sorted(body.findall("site"), key=lambda site: site.get("name")),
        ]:
            landmarks.append(
                (
                    node.get("name"),
                    tuple(
                        tuple(map(float, node.get(key, "").split()))
                        for key in (
                            "pos",
                            "quat",
                            "euler",
                            "axisangle",
                            "xyaxes",
                            "zaxis",
                        )
                    ),
                )
            )
    return landmarks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--view", choices=["ego", "third"], required=True)
    parser.add_argument("--video", type=Path, help="Default: matching sample RGB video")
    parser.add_argument(
        "--asset", type=Path, help="EP21 registered room/trays or lobby chair asset ZIP"
    )
    parser.add_argument("--output", type=Path, required=True, help="New run directory")
    parser.add_argument(
        "--reuse-sample",
        action="store_true",
        help="Reuse the verified sample MANO, or same-video lobby and FlowHMR stages",
    )
    parser.add_argument(
        "--refit-ego-prior",
        action="store_true",
        help="Run all four EgoMo3R stages for each EP21 window in the new output directory",
    )
    args = parser.parse_args()
    if args.refit_ego_prior and args.view != "ego":
        parser.error("--refit-ego-prior applies to the ego profile")
    ego = args.view == "ego"
    video = (args.video or (EP21 if ego else PUSH)).resolve(strict=True)
    asset = (
        args.asset
        or (TRAY / "ep21_tray_scene_mjcf.zip" if ego else CHAIR / "asset.zip")
    ).resolve(strict=True)
    video_hash, asset_hash = digest(video), digest(asset)
    if ego and video_hash != EP21_HASH:
        parser.error(
            "The current ego body and room calibration is specific to the EP21 video."
        )
    if ego and ep21_landmarks(asset) != ep21_landmarks(
        TRAY / "ep21_tray_scene_mjcf.zip"
    ):
        parser.error(
            "The supplied EP21 support and grip sites differ from the registered room."
        )
    if (
        not ego
        and args.reuse_sample
        and (
            video_hash != PUSH_HASH
            or asset_hash
            != "7deee153265e089456cd2f5cc231164732f9a1d040b230292626db9c196dfe3b"
        )
    ):
        parser.error(
            "The cached third-person stages belong to the original push clip and chair."
        )
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    logs = out / "logs"
    logs.mkdir()
    replay = out / "replay"
    manifest = {
        "view": args.view,
        "video": str(video),
        "video_sha256": video_hash,
        "asset": str(asset),
        "asset_sha256": asset_hash,
        "reuse_sample": args.reuse_sample,
        "stages": {},
    }

    def save():
        (out / "manifest.tmp").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
        )
        (out / "manifest.tmp").replace(out / "manifest.json")

    def run(name, command, *, cwd=ROOT, **env):
        print(name, flush=True)
        manifest["stages"][name] = "running"
        save()
        with (logs / (name + ".log")).open("w") as log:
            try:
                subprocess.run(
                    command,
                    cwd=cwd,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env={**os.environ, **env},
                    check=True,
                )
            except (OSError, subprocess.CalledProcessError):
                manifest["stages"][name] = "failed"
                save()
                print(log.name, flush=True)
                raise
        manifest["stages"][name] = "complete"
        save()

    save()
    if ego:
        if args.reuse_sample:
            hands = ROOT / "outputs/ep21-hand-pose/hamer-clean/hamer_temporal_pose.npz"
        else:
            hands = out / "hands/hamer_temporal_pose.npz"
            run(
                "hamer",
                [
                    "bash",
                    "-c",
                    'source .runtime/egoenv.sh && exec python "$@"',
                    "hamer",
                    SCRIPTS / "hamer_mano/run.py",
                    video,
                    "--output",
                    hands.parent,
                ],
            )
        manifest["mano"] = str(hands)
        prior = ROOT / ".runtime/EgoMo3R/outputs/ring"
        saved = [
            prior / f"ep21_{start:03d}/egomo3r/4_smpl_params.pth"
            for start in (0, 67, 133)
        ]
        if args.refit_ego_prior or not all(file.is_file() for file in saved):
            run(
                "egomo3r",
                ["bash", ROOT / ".runtime/ep21/human/run.sh", video, out / "egomo3r"],
            )
            prior = out / "egomo3r/outputs/ring"
        manifest["body_prior"] = str(prior)
        scene = out / "matcha/ep21_scene.zip"
        run(
            "matcha",
            [
                "bash",
                SCRIPTS / "interaction/ep21_matcha.sh",
                scene.parent,
                asset,
                hands,
            ],
        )
        manifest["scene"] = str(scene)
        run(
            "smplx_and_replay",
            ["bash", SCRIPTS / "run_ep21_smplx.sh", "--rebuild-body", replay, hands],
            EP21_SCENE_ZIP=str(scene),
            EP21_PRIOR_ROOT=str(prior),
        )
        preview = replay / "ep21_scene_body.mp4"
    else:
        if args.reuse_sample:
            scene = (
                ROOT
                / "outputs/office-chair-lobby-reconstructed/office_chair_lobby_mjcf.zip"
            )
            motion = (
                ROOT
                / "outputs/rgb-interaction/run-rs19ei_q/office-chair-push-mocap-walk"
            )
        else:
            scene = out / "lobby/lobby_mjcf.zip"
            run(
                "matcha", ["bash", SCRIPTS / "lobby/run.sh", video, asset, scene.parent]
            )
            run(
                "flowhmr",
                ["bash", SCRIPTS / "rgb_to_smplh.sh", video, "--static_camera"],
                FLOWHMR_RGB_OUTPUT=str(out / "flowhmr"),
                OMP_NUM_THREADS=os.getenv("OMP_NUM_THREADS", "4"),
                MKL_NUM_THREADS=os.getenv("MKL_NUM_THREADS", "4"),
            )
            matches = list((out / "flowhmr").glob("run-*/*/flowhmr_latest.npz"))
            if len(matches) != 1:
                raise ValueError(
                    f"Expected one FlowHMR motion in this run, got {matches}"
                )
            motion = matches[0].parent
        manifest.update(scene=str(scene), flowhmr=str(motion))
        replay.mkdir()
        run(
            "register",
            [
                ROOT / ".runtime/flowhmr-env/bin/python",
                SCRIPTS / "interaction/register.py",
                video,
                asset,
                scene,
                motion,
                replay,
            ],
            cwd=FLOW,
            PYTHONPATH=str(FLOW),
            OPENBLAS_NUM_THREADS=os.getenv("OPENBLAS_NUM_THREADS", "4"),
        )
        run(
            "render",
            [PREVIEW, replay / "replay.py", "--render", replay / "push_scene.mp4"],
            MUJOCO_GL="egl",
            LP_NUM_THREADS=os.getenv("LP_NUM_THREADS", "6"),
        )
        preview = replay / "push_scene.mp4"
    run(
        "verify",
        [PREVIEW, SCRIPTS / "interaction/verify.py", video, replay, preview],
        MUJOCO_GL="egl",
    )
    manifest.update(
        replay=str(replay / "replay.py"), preview=str(preview), status="complete"
    )
    save()


if __name__ == "__main__":
    main()
