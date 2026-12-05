"""从第一视角视频重建并时序优化双手 MANO。"""

import argparse
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parent
RUNTIME = HERE.parents[1] / ".runtime"


def worker(python, script, *args):
    # These two installed environments have their own NumPy/OpenCV versions.
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    subprocess.run([python, HERE / script, *args], check=True, env=env)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""在项目根目录运行
  source .runtime/egoenv.sh
  python scripts/hamer_mano/run.py VIDEO --output DIR [--compare]

hamer_temporal_pose.npz 保存相机坐标系下的手腕旋转和平移、15 个手指关节旋转、
每只手固定的 MANO 形状、21 个关节、778 个顶点和相机内参。左右手顺序为
[left, right]。valid 标记每帧可用的手，缺失位置以 NaN 表示。深度使用标称焦距。
hamer_temporal_mano.mp4 为优化后的网格投影和手腕轨迹。""",
    )
    parser.add_argument("video", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="输出目录")
    parser.add_argument("--boxes", type=Path, help="复用已经按左右手关联的 (T,2,5) NPY 检测框")
    parser.add_argument("--compare", action="store_true", help="额外输出逐帧 HaMeR 与优化结果并排视频")
    args = parser.parse_args()

    import cv2
    import torch
    from flow import surface_flow
    from inference import load_model, reconstruct
    from optimize import refine
    from render import render
    from video import open_video

    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    with open_video(args.video) as cap:
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if count < 1 or cap.get(cv2.CAP_PROP_FPS) <= 0:
            raise ValueError("Expected a video with a known frame count and positive frame rate")

    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output) as tmp:
        stage = Path(tmp)
        box_file = args.boxes
        if box_file is None:
            box_file = stage / "boxes.npy"
            detector = Path(os.environ.get("HAND_DETECTOR_ROOT", "/tmp/sparkmorph-wilor"))
            worker(
                detector / "cuda-env/bin/python",
                "detect.py",
                args.video,
                detector / "assets/pretrained_models/detector.pt",
                box_file,
            )
        boxes = np.load(box_file)
        if boxes.shape != (count, 2, 5):
            raise ValueError(f"Expected boxes of shape ({count}, 2, 5), got {boxes.shape}")
        present = boxes[np.isfinite(boxes).all(-1)]
        if (
            not (np.isfinite(boxes).all(-1) | np.isnan(boxes).all(-1)).all()
            or (present[:, 2:4] <= present[:, :2]).any()
        ):
            raise ValueError("Each box must be valid xyxy + confidence or five NaNs")

        print("Estimating per-frame HaMeR poses", flush=True)
        model = load_model(RUNTIME)
        torch.backends.cuda.matmul.allow_tf32 = True
        raw = reconstruct(args.video, boxes, model)
        torch.backends.cuda.matmul.allow_tf32 = False
        mano = model.mano
        del model
        print("Measuring fingertips and surface motion", flush=True)
        assets = RUNTIME / "handstudy"
        landmarks = stage / "tips.npy"
        worker(
            assets / "mp-env/bin/python",
            "landmarks.py",
            args.video,
            box_file,
            assets / "hand_landmarker.task",
            landmarks,
        )
        flow = surface_flow(args.video, raw)
        fitted = refine(mano, raw, np.load(landmarks), flow)
        np.savez_compressed(stage / "hamer_temporal_pose.npz", **fitted)
        print("Rendering MANO projection", flush=True)
        render(args.video, fitted, stage, baseline=raw if args.compare else None)
        for path in stage.glob("*.mp4"):
            path.replace(args.output / path.name)
        pose_file = stage / "hamer_temporal_pose.npz"
        pose_file.replace(args.output / pose_file.name)


if __name__ == "__main__":
    main()
