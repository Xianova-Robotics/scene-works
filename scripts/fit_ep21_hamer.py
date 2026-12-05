"""Retarget the EP21 HaMeR hands to the room-aligned SMPL-X body at video rate."""
import argparse
from pathlib import Path
import numpy as np
import torch
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation, Slerp
from modiff.dataset.smpl_utils import get_smpl

from ep21_joint_limits import rotation_matrix
from refine_ep21_hamer_wrists import body_rotations, gpu as tensor, refine_release

root = Path(__file__).resolve().parents[1]
baseline = root / 'outputs/ep21-tray-transfer/human-anatomy'
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--body-dir', type=Path, default=baseline)
parser.add_argument('--hands', type=Path, default=root/'outputs/ep21-hand-pose/hamer_pose.npz')
parser.add_argument('--output-dir', type=Path, default=baseline.with_name('human-hamer'))
parser.add_argument('--refine-wrists', action='store_true',
                    help='Also fit the two wrist projections after the final set-down.')
args = parser.parse_args()
dest = args.output_dir
dest.mkdir(exist_ok=True, parents=True)
source = np.load(args.hands)
motion = np.load(args.body_dir / 'motion.npz')
old = torch.load(args.body_dir / 'smplx_room.pth', weights_only=True, map_location='cpu')
ticks = motion['source_indices']
time = source['timestamp_s']
frames = np.arange(len(time))
if (len(time) != 638 or not np.allclose(time, frames/30)
        or source['valid'].shape != (638, 2) or source['valid'].sum(axis=0).min() < 2):
    raise ValueError('Expected the 638-frame EP21 timeline and observations for each hand')
assert source['side_names'].tolist() == ['left', 'right']
sample = frames.clip(ticks[0], ticks[-1])


def linear(a):
    return interp1d(ticks, a, axis=0)(sample).astype('f')


def rotations(a):
    tracks = a.reshape(len(ticks), -1, 3, 3).transpose(1, 0, 2, 3)
    res = [Slerp(ticks, Rotation.from_matrix(track))(sample).as_matrix() for track in tracks]
    return np.stack(res, axis=1).reshape((len(frames), *a.shape[1:])).astype('f')


def smooth_rot(a, valid):
    # Slerp between genuine observations, holding the nearest pose at clip boundaries.
    seen = frames[valid]
    rotations = Rotation.from_matrix(a)
    if not valid.all():
        rotations = Slerp(seen, rotations)(frames.clip(seen[0], seen[-1]))
    track = rotations.as_quat()
    # Resolve quaternion signs before the short symmetric temporal filter.
    signs = np.where((track[1:] * track[:-1]).sum(1) < 0, -1, 1)
    track[1:] *= signs.cumprod()[:, None]
    return Rotation.from_quat(gaussian_filter1d(track, .8, axis=0, mode='nearest')).as_matrix()


def palm_basis(wrist, middle, index, little):
    forward = middle - wrist
    forward /= np.linalg.norm(forward, axis=-1, keepdims=True)
    normal = np.cross(forward, index - little)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    return np.stack([forward, np.cross(normal, forward), normal], axis=-1)


params = {k: (rotations(v.numpy()) if v.shape[-2:] == (3,3) else linear(v.numpy()))
          for k,v in old.items() if k not in ('left_hand_pose','right_hand_pose')}
model = get_smpl().cuda()
with torch.no_grad():
    rest = model(betas=tensor(params['betas'][:1])).joints[0].cpu().numpy()
camera = rotations(motion['camera_rotation'])
scale = float(motion['body_scale'])
body = params['body_pose']
world = body_rotations(params, model)

# A bounded forearm twist gives the wrist extra rotation without freeing the
# shoulder. Penalize displacement of the wrist from its scene-space grip.
for s, side in enumerate(source['side_names']):
    elbow, wrist, first = 18+s, 20+s, 25+15*s
    valid = source['valid'][:,s]
    h = source['joints_camera'][valid,s]
    observed = palm_basis(h[:,0], h[:,9], h[:,5], h[:,17])
    neutral = palm_basis(rest[wrist], rest[first+3], rest[first], rest[first+6])
    target_world = smooth_rot(camera[valid] @ observed @ neutral.T, valid)
    shoulder = world[model.parents[elbow].item()]
    target = tensor(shoulder.transpose(0,2,1) @ target_world)
    forearm = tensor(rest[wrist] - rest[elbow]) * scale
    old_elbow = tensor(body[:,elbow-1].copy())
    initial_e = Rotation.from_matrix(body[:,elbow-1]).as_euler('xyz')
    initial_w = Rotation.from_matrix(body[:,wrist-1]).as_euler('xyz')
    initial = tensor(np.column_stack([initial_e[:,0], initial_w]))
    limit = tensor(np.deg2rad([80,78,65,65]))
    u = torch.atanh((initial/limit).clamp(-.995,.995)).requires_grad_()
    yz = tensor(initial_e[:,1:])
    opt = torch.optim.Adam([u], lr=.045)
    for _ in range(300):
        angle = u.tanh()*limit
        e = rotation_matrix(torch.cat([angle[:,:1],yz],dim=1))
        w = rotation_matrix(angle[:,1:])
        loss = (e @ w-target).square().mean() + 80*((e-old_elbow) @ forearm).square().mean()
        loss += .008*(angle-initial).square().mean() + .10*angle.diff(dim=0).square().mean()
        loss += .12*angle.diff(n=2,dim=0).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        angle = u.tanh()*limit
        e = rotation_matrix(torch.cat([angle[:,:1],yz],dim=1))
        w = rotation_matrix(angle[:,1:])
        body[:,elbow-1] = e.cpu().numpy()
        body[:,wrist-1] = w.cpu().numpy()
        achieved = shoulder @ body[:,elbow-1] @ body[:,wrist-1]
    err = Rotation.from_matrix(achieved.transpose(0,2,1) @ target_world).magnitude()
    print(side,'palm orientation residual degrees (p50,p95)',np.rad2deg(np.percentile(err,[50,95])),flush=True)
    # The exporter already mirrors the left joint rotations into left MANO axes.
    aa = source['hand_pose_axis_angle'][valid,s]
    params[f'{side}_hand_pose'] = np.stack(
        [smooth_rot(Rotation.from_rotvec(track).as_matrix(), valid) for track in aa.transpose(1,0,2)],
        axis=1).astype('f')

vertices, joints = [], []
with torch.inference_mode():
    for i in range(0,len(frames),48):
        result = model(**{k:tensor(v[i:i+48]) for k,v in params.items()})
        vertices.append(result.vertices.cpu().numpy()*scale)
        joints.append(result.joints.cpu().numpy()*scale)
joints = np.concatenate(joints)
vertices = np.concatenate(vertices)
assert np.isfinite(vertices).all()
oldj = motion['joints']
wrist_shift = np.linalg.norm(joints[ticks,20:22]-oldj[:,20:22],axis=-1)
print('wrist shifts cm (p50,p95,max)',np.percentile(100*wrist_shift,[50,95,100]),flush=True)
assert np.max(abs(joints[ticks,:18]-oldj[:,:18])) < .0001
cpu_params = {k:torch.from_numpy(v) for k,v in params.items()}
camera_xyz = linear(motion['camera_xyz'])
if args.refine_wrists:
    refine_release(cpu_params, joints, vertices, camera, camera_xyz, source, model, rest*scale, scale)
np.savez_compressed(dest/'motion.npz', vertices=vertices, joints=joints, faces=motion['faces'],
                    body_scale=scale, standing_height_m=motion['standing_height_m'],
                    fps=30., hand_observed=source['valid'], source_indices=frames, camera_rotation=camera, camera_xyz=camera_xyz,
                    **{k:linear(motion[k]) for k in ('trays','support','palm_target')})
torch.save(cpu_params,dest/'smplx_room.pth')
