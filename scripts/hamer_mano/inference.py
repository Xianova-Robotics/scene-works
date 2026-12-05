"""HaMeR checkpoint loading, canonical right-hand inference and camera-space export."""

import builtins
import inspect
import sys
import types

import cv2
import numpy as np
import torch
import yaml
from scipy.spatial.transform import Rotation
from video import crop, frames, open_video
from yacs.config import CfgNode


def load_model(runtime):
    # The legacy MANO pickle requires chumpy and its original NumPy/Python aliases.
    sys.path.insert(0, str(runtime / "chumpy"))
    inspect.getargspec = inspect.getfullargspec
    for name in ("bool", "int", "float", "complex", "object", "str", "unicode"):
        if name not in np.__dict__:
            setattr(np, name, str if name == "unicode" else getattr(builtins, name))

    assets = runtime / "ep10"
    source = assets / "hamer-main/hamer"
    # Import only upstream inference components. Package initializers pull in training dependencies.
    for sub in ("", ".models", ".utils"):
        module = types.ModuleType("hamer" + sub)
        module.__path__ = [str(source / sub.lstrip("."))]
        sys.modules[module.__name__] = module
    from hamer.models.backbones import create_backbone
    from hamer.models.heads import build_mano_head
    from hamer.models.mano_wrapper import MANO

    weights = runtime / "WiLoR-mini/weights"
    cfg = CfgNode(yaml.safe_load((assets / "model_config.yaml").read_text()))
    cfg.MANO.MEAN_PARAMS = str(weights / "mano_mean_params.npz")
    model = torch.nn.Module()
    model.backbone = create_backbone(cfg)
    model.mano_head = build_mano_head(cfg)
    model.mano = MANO(model_path=str(weights / "MANO_RIGHT.pkl"), create_body_pose=False)
    state = torch.load(assets / "hamer.ckpt", map_location="cpu", weights_only=False, mmap=True)
    missing = model.load_state_dict(state["state_dict"], strict=False).missing_keys
    parameter_names = dict(model.named_parameters())
    if any(not key.startswith("mano.") or key in parameter_names for key in missing):
        raise ValueError(f"Incomplete HaMeR checkpoint: {missing}")
    return model.eval().requires_grad_(False).cuda()


@torch.inference_mode()
def predict(model, items, arrays, size, focal):
    patches, indices, sides, centers, spans = zip(*items)
    image = torch.from_numpy(np.stack(patches)).cuda().float().flip([-1]) / 255
    image = (image - image.new_tensor([0.485, 0.456, 0.406])) / image.new_tensor([0.229, 0.224, 0.225])
    features = model.backbone(image.permute(0, 3, 1, 2)[:, :, :, 32:-32])
    pose, camera, _ = model.mano_head(features)
    hand = model.mano(**pose, pose2rot=False)
    sign = 2 * np.asarray(sides) - 1
    mirror = np.column_stack([sign, np.ones((len(items), 2))])
    joints = hand.joints.cpu().numpy() * mirror[:, None]
    vertices = hand.vertices.cpu().numpy() * mirror[:, None]
    camera = camera.cpu().numpy()
    camera[:, 1] *= sign
    scaled_span = np.asarray(spans) * camera[:, 0] + 1e-9
    translation = np.column_stack(
        [
            2 * (np.stack(centers) - size / 2) / scaled_span[:, None] + camera[:, 1:],
            2 * focal / scaled_span,
        ]
    )
    idx = np.array(indices), np.array(sides)
    rotation = Rotation.from_matrix(pose["global_orient"].reshape(-1, 3, 3).cpu().numpy()).as_matrix()
    fingers = Rotation.from_matrix(pose["hand_pose"].reshape(-1, 3, 3).cpu().numpy()).as_rotvec()
    fingers = fingers.reshape(-1, 15, 3)
    fingers[..., 1:] *= sign[:, None, None]
    arrays["wrist_rotation_matrix"][idx] = mirror[:, :, None] * rotation * mirror[:, None, :]
    arrays["hand_pose_axis_angle"][idx] = fingers
    arrays["betas"][idx] = pose["betas"].cpu().numpy()
    arrays["joints_camera"][idx] = joints + translation[:, None]
    arrays["vertices_camera"][idx] = vertices + translation[:, None]
    arrays["mano_translation_camera"][idx] = translation
    arrays["wrist_translation_camera"][idx] = arrays["joints_camera"][idx][:, 0]


def reconstruct(video, boxes, model):
    shapes = {
        "wrist_rotation_matrix": (3, 3),
        "hand_pose_axis_angle": (15, 3),
        "betas": (10,),
        "wrist_translation_camera": (3,),
        "mano_translation_camera": (3,),
        "joints_camera": (21, 3),
        "vertices_camera": (778, 3),
    }
    arrays = {k: np.full((*boxes.shape[:2], *shape), np.nan, np.float32) for k, shape in shapes.items()}
    valid = np.isfinite(boxes).all(-1)
    batch = []
    with open_video(video) as cap:
        size = np.array(
            [cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)], np.float32
        )
        fps = cap.get(cv2.CAP_PROP_FPS)
        focal = 5000 / 256 * max(size)
        for i, frame in frames(cap, len(boxes)):
            for side in np.flatnonzero(valid[i]):
                box = boxes[i, side]
                center = (box[:2] + box[2:4]) / 2
                span = 2.5 * max(box[2:4] - box[:2])
                crop_center = center.copy()
                if side == 0:
                    crop_center[0] = size[0] - 1 - center[0]
                patch, _, _ = crop(frame[:, ::-1] if side == 0 else frame, crop_center, span)
                batch.append((patch, i, side, center, span))
                if len(batch) == 12:
                    predict(model, batch, arrays, size, focal)
                    batch.clear()
        if batch:
            predict(model, batch, arrays, size, focal)
    if (
        not all(np.isfinite(value[valid]).all() for value in arrays.values())
        or (arrays["vertices_camera"][valid, :, 2] <= 0).any()
    ):
        raise ValueError("HaMeR returned nonfinite geometry or nonpositive depth")
    return dict(
        **arrays,
        faces=model.mano.faces,
        valid=valid,
        boxes_xyxy_conf=boxes,
        side_names=["left", "right"],
        timestamp_s=np.arange(len(boxes)) / fps,
        image_size_wh=size,
        K=np.array([[focal, 0, size[0] / 2], [0, focal, size[1] / 2], [0, 0, 1]]),
        camera_axes="x right, y down, z forward; nominal focal length from demo, not calibrated",
        source="HaMeR",
        rotation_convention="root orientation relative to side-specific MANO rest, camera coordinates",
    )
