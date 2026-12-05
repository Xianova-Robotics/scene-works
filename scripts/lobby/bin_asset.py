"""Reconstruct the static litter bin using the calibrated depth of this run."""

import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from geometry import BIN_CROP, bin_slices, f, pp, save_image
from PIL import Image
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
from sam3d_common import DEFAULT_WEIGHTS, load_pipeline


def main(base):
    work = Path("work")
    image = np.asarray(Image.open(work / "background.jpg"))
    height, width = image.shape[:2]
    scale = width / 960
    crop_slice = bin_slices(width)
    crop = image[crop_slice].copy()
    offset = np.rint(np.array(BIN_CROP[:2]) * scale)
    predictor = SAM2ImagePredictor(
        build_sam2(
            "configs/sam2.1/sam2.1_hiera_l.yaml",
            str(base / "checkpoints/sam2.1_hiera_large.pt"),
        )
    )
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        predictor.set_image(crop)
        points = np.array(
            [
                [100, 161],
                [126, 202],
                [119, 244],
                [83, 147],
                [67, 198],
                [164, 192],
                [157, 243],
            ]
        )
        masks, scores, _ = predictor.predict(
            point_coords=points * scale - offset,
            point_labels=np.array([1, 1, 1, 1, 0, 0, 0]),
            box=np.array([75, 139, 165, 289]) * scale - np.tile(offset, 2),
            multimask_output=True,
        )
    mask = masks[scores.argmax()] > 0
    if mask.sum() < 100 or mask.all():
        raise ValueError("Empty or invalid bin segmentation")
    alpha = np.zeros((height, width), "uint8")
    alpha[crop_slice] = 255 * mask
    save_image(work / "bin_mask.png", alpha)
    del predictor
    torch.cuda.empty_cache()
    z = cv2.resize(np.load(work / "metric.npy"), (width, height))[crop_slice]
    y, x = np.indices(z.shape)
    cx, cy = pp * width - offset
    focal = f * width
    h, w = z.shape
    xyz = np.stack([(cx - x - 0.5) * z / focal, (cy - y - 0.5) * z / focal, z]).astype(
        "f"
    )
    pipe, _ = load_pipeline(DEFAULT_WEIGHTS, external_depth=True)

    def pointmap(_image, pointmap=None):
        return {
            "pointmap": torch.from_numpy(xyz).to(pipe.device),
            "intrinsics": torch.tensor(
                [[focal / w, 0, cx / w], [0, focal / h, cy / h], [0, 0, 1]],
                device=pipe.device,
                dtype=torch.float32,
            ),
            "pts_color": torch.from_numpy(crop.transpose(2, 0, 1).copy()).float() / 255,
        }

    pipe.compute_pointmap = pointmap
    with torch.inference_mode():
        result = pipe.run(
            np.dstack([crop, alpha[crop_slice]]),
            seed=42,
            with_mesh_postprocess=False,
            with_texture_baking=False,
            with_layout_postprocess=False,
            use_vertex_color=True,
            stage1_inference_steps=25,
            stage2_inference_steps=25,
        )
    result["glb"].export(work / "bin.glb")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
