"""Jointly fit valid frame/hand slots to HaMeR, fingertip and surface-flow observations."""

import numpy as np
import roma
import torch
from video import project


def robust(error, scale):
    return ((1 + error.square().sum(-1) / scale**2).sqrt() - 1).mean() * scale**2


def rotation_cost(rotation, pairs, triples, velocity, acceleration):
    def increment(a, b):
        return rotation[a].transpose(-1, -2) @ rotation[b]

    cost = 0.0
    if pairs.shape[1]:
        relative = increment(*pairs) - torch.eye(3, device=rotation.device)
        cost += velocity * relative.square().sum((-1, -2)).mean() / 2
    if triples.shape[1]:
        a, b, c = triples
        change = increment(b, c) - increment(a, b)
        cost += acceleration * change.square().sum((-1, -2)).mean() / 2
    return cost


def refine(mano, raw, tips, flow):
    valid = raw["valid"]
    if not valid.any():
        return dict(raw, source="HaMeR temporal optimization")
    device = next(mano.buffers()).device

    def tensor(a, dtype=torch.float32):
        return torch.as_tensor(a, device=device, dtype=dtype)

    def indices(a):
        return tensor(a, torch.long)

    # Pack only observed hands. Only consecutive observations of the same hand contribute temporal penalties.
    slots = np.full(valid.shape, -1, int)
    slots[valid] = np.arange(valid.sum())

    def neighbors(length):
        if len(slots) < length:
            return indices(np.empty((length, 0), int))
        windows = np.lib.stride_tricks.sliding_window_view(slots, length, axis=0)
        return indices(windows[(windows >= 0).all(-1)].T)

    pairs, triples = neighbors(2), neighbors(3)
    side = np.where(valid)[1]
    mirror = tensor([[-1, 1, 1], [1, 1, 1]])[indices(side)]
    mirror_matrix = torch.diag_embed(mirror)
    initial_wrist = tensor(raw["wrist_translation_camera"][valid])
    initial_root = mirror_matrix @ tensor(raw["wrist_rotation_matrix"][valid]) @ mirror_matrix
    finger_sign = mirror * mirror[:, :1]
    initial_fingers = roma.rotvec_to_rotmat(
        tensor(raw["hand_pose_axis_angle"][valid]) * finger_sign[:, None]
    )
    shape = tensor(raw["betas"][valid])
    for s in np.unique(side):
        mask = indices(np.flatnonzero(side == s))
        shape[mask] = shape[mask].median(0).values
    focal = float(raw["K"][0, 0])
    center = tensor(raw["K"][:2, 2])
    baseline = project(tensor(raw["joints_camera"][valid]), focal, center)
    wrist_uv = project(initial_wrist, focal, center)

    # Keep only fingertips reproduced by both crop views, and limit their pull behind occluders.
    joint_ids = np.array([4, 8, 12, 16, 20])
    views = tips[valid]
    agree = np.linalg.norm(views[:, 0] - views[:, 1], axis=-1) < 3
    hand_id, tip_id = np.where(agree & (agree.sum(1) >= 2)[:, None])
    tip_index = indices(hand_id), indices(joint_ids[tip_id])
    target = tensor(views.mean(1)[hand_id, tip_id])
    boxes = raw["boxes_xyxy_conf"][valid][hand_id]
    limit = tensor(0.26 * (boxes[:, 2:4] - boxes[:, :2]).max(axis=1)).clamp(6, 12)
    weights = (
        (1 - (baseline[tip_index] - target).norm(dim=-1).square() / limit.square()).clamp_min(0).square()
    )

    times, mesh_indices, bary, displacement = flow
    start, end, hand = times.T
    start, end = indices(slots[start, hand]), indices(slots[end, hand])
    mesh_indices, bary, displacement = (
        indices(mesh_indices),
        tensor(bary)[:, :, None],
        tensor(displacement),
    )

    def material(vertices, time):
        point = (vertices[time[:, None], mesh_indices] * bary).sum(1)
        return project(point, focal, center)

    def parameter(*shape):
        return torch.nn.Parameter(torch.zeros(*shape, device=device))

    n = len(side)
    root_delta, finger_delta, pixel_offset, depth_delta = (
        parameter(n, 3),
        parameter(n, 15, 3),
        parameter(n, 2),
        parameter(n, 1),
    )

    def geometry():
        root = roma.rotvec_to_rotmat(root_delta) @ initial_root
        fingers = roma.rotvec_to_rotmat(finger_delta) @ initial_fingers
        hand = mano(global_orient=root[:, None], hand_pose=fingers, betas=shape)
        depth = initial_wrist[:, 2:] * (0.05 * depth_delta).exp()
        wrist = torch.cat([(wrist_uv + pixel_offset - center) * depth / focal, depth], -1)
        translation = wrist - hand.joints[:, 0] * mirror
        joints = hand.joints * mirror[:, None] + translation[:, None]
        vertices = hand.vertices * mirror[:, None] + translation[:, None]
        return root, fingers, translation, joints, vertices

    optimizer = torch.optim.Adam(
        [
            {"params": [root_delta, finger_delta], "lr": 0.019},
            {"params": [pixel_offset], "lr": 0.14},
            {"params": [depth_delta], "lr": 0.07},
        ]
    )
    print(
        f"Refining {n} hand poses with {int((weights > 0).sum())} fingertips and {len(start)} surface tracks",
        flush=True,
    )
    for step in range(180):
        if step in (95, 145):
            for group in optimizer.param_groups:
                group["lr"] *= 0.36
        optimizer.zero_grad()
        root, fingers, _, joints, vertices = geometry()
        uv = project(joints, focal, center)
        loss = (
            0.65 * robust(uv - baseline, 2)
            + 3.8 * root_delta.square().sum(-1).mean()
            + 3 * finger_delta.square().sum(-1).mean()
            + 0.22 * depth_delta.square().mean()
            + rotation_cost(root, pairs, triples, 30, 105)
            + rotation_cost(fingers, pairs, triples, 7, 32)
        )
        if triples.shape[1]:
            a, b, c = triples
            log_depth = joints[:, 0, 2].log()
            loss += 0.36 * robust(uv[c] - 2 * uv[b] + uv[a], 1.5)
            loss += 110 * (log_depth[c] - 2 * log_depth[b] + log_depth[a]).square().mean()
        if len(start):
            loss += 1.9 * robust(
                material(vertices, end) - material(vertices, start) - displacement, 1.25
            )
        if len(target):
            residual = (uv[tip_index] - target).square().sum(-1)
            loss += 0.54 * (weights * 2 * torch.log1p(residual / 4)).sum() / weights.sum().clamp_min(1)
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        root, fingers, translation, joints, vertices = geometry()
        updates = {
            "wrist_rotation_matrix": mirror_matrix @ root @ mirror_matrix,
            "hand_pose_axis_angle": roma.rotmat_to_rotvec(fingers) * finger_sign[:, None],
            "betas": shape,
            "wrist_translation_camera": joints[:, 0],
            "mano_translation_camera": translation,
            "joints_camera": joints,
            "vertices_camera": vertices,
        }
        result = dict(raw, source="HaMeR temporal optimization")
        for name, value in updates.items():
            if not torch.isfinite(value).all():
                raise ValueError(f"Nonfinite optimized {name}")
            result[name] = raw[name].copy()
            result[name][valid] = value.cpu().numpy()
        return result
