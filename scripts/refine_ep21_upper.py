"""Regularize EP21's spine and neck on the height-calibrated motion."""
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from pytorch3d.transforms import axis_angle_to_matrix
from modiff.dataset.smpl_utils import get_smpl

root = Path(__file__).resolve().parents[1] / 'outputs/ep21-tray-transfer'
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--body-root', type=Path, default=root)
root = parser.parse_args().body_root
source = root / 'human-height'
out = root / 'human-posture'
out.mkdir(exist_ok=True)

def gpu(array):
    return torch.as_tensor(array, device='cuda', dtype=torch.float32)

with np.load(source / 'motion.npz') as motion:
    data = {key: motion[key] for key in motion.files if key not in ('vertices', 'joints')}
    old_joints = gpu(motion['joints'])
scale = float(data['body_scale'])
params = torch.load(source / 'smplx_room.pth', map_location='cuda', weights_only=True)
model = get_smpl().cuda()
with torch.no_grad():
    neutral = model(betas=params['betas'][:1]).joints[0] * scale

parents = model.parents.tolist()
saved_pose = params['body_pose']
root_rot = params['global_orient']
pelvis = old_joints[:, 0]
right = -root_rot[:, :, 0]
camera = gpu(data['camera_xyz'])
clock = np.arange(len(pelvis))/float(data['fps'])
walking = gpu(np.maximum.reduce([
    np.clip((clock-start)/.45,0,1)*np.clip((end-clock)/.45,0,1)
    for start, end in [(1.4, 5.8), (14.1, 18.2)]
]))

def forward(local):
    pos = [pelvis]
    rot = [root_rot]
    for k in range(1,22):
        parent = parents[k]
        pos.append(pos[parent]+rot[parent]@(neutral[k]-neutral[parent]))
        rot.append(rot[parent]@local[:,k-1])
    return torch.stack(pos,1),torch.stack(rot,1)

_, old_global = forward(saved_pose)
mount = (neutral[23]+neutral[24])*.5-neutral[15]+scale*gpu([0,.045,.036])
# Constrain local rotation vectors around the pelvis/neck axes. The camera
# residual is soft because both its attachment and room registration are approximate.
neck_ids = [12,15]
angles_deg = [[42,29,13],[44,30,15]]
caps = gpu(np.deg2rad(angles_deg))
neck_index = [joint-1 for joint in neck_ids]
raw_neck = Rotation.from_matrix(saved_pose[:,neck_index].reshape(-1,3,3).cpu().numpy()).as_rotvec()
raw_neck = gpu(raw_neck.reshape(len(pelvis),2,3))
neck = torch.atanh((raw_neck/caps).clamp(-.70,.70)).requires_grad_()

active = [3,6,9,13,14,16,17,18,19,20,21]
active_index = [j-1 for j in active]
delta = torch.zeros((len(pelvis),len(active),3),device='cuda',requires_grad=True)
opt = torch.optim.Adam([delta,neck],lr=.025)

for _ in range(580):
    local = saved_pose.clone()
    local[:,active_index] = saved_pose[:,active_index] @ axis_angle_to_matrix(delta)
    local[:,neck_index] = axis_angle_to_matrix(caps*torch.tanh(neck))
    pos,rot = forward(local)

    shoulders = pos[:,17]-pos[:,16]
    shoulder_midpoint = (pos[:,16]+pos[:,17])*.5
    neck_from_chest = pos[:,12]-shoulder_midpoint
    head_from_chest = pos[:,15]-shoulder_midpoint
    head_side = (head_from_chest*right).sum(-1)
    chest_side = ((pos[:,12]-pelvis)*right).sum(-1)
    camera_error = pos[:,15]+rot[:,15]@mount-camera
    # Retain the wrists at the tray while removing side-bending compensation.
    loss = 130*(pos[:,20:22]-old_joints[:,20:22]).square().mean()
    loss += 2.2*(rot[:,20:22]-old_global[:,20:22]).square().mean()
    loss += (9+22*walking).mul(shoulders[:,2].square()).mean()
    loss += (8+22*walking).mul(head_side.square()).mean()
    loss += (1+14*walking).mul(chest_side.square()).mean()
    loss += 5*(neck_from_chest*right).sum(-1).square().mean()
    loss += 1.3*(rot[:,15]-old_global[:,15]).square().mean()
    loss += 2.0*torch.nn.functional.huber_loss(camera_error,gpu([0,0,0]).expand_as(camera_error),delta=.055)
    loss += 6*(pos[:,12]-old_joints[:,12]).square().mean()
    loss += .08*delta.square().mean()+.21*delta.diff(dim=0).square().mean()+.045*neck.diff(dim=0).square().mean()
    opt.zero_grad()
    loss.backward()
    opt.step()

with torch.no_grad():
    local = saved_pose.clone()
    local[:,active_index] = saved_pose[:,active_index] @ axis_angle_to_matrix(delta)
    local[:,neck_index] = axis_angle_to_matrix(caps*torch.tanh(neck))
    params['body_pose'] = local
    fitted = model(**params)
    vertices = fitted.vertices.cpu().numpy()*scale
    joints = fitted.joints.cpu().numpy()*scale
    assert np.isfinite(vertices).all()
    used_lower = [0,1,2,4,5,7,8,10,11]
    np.testing.assert_allclose(joints[:,used_lower],old_joints[:,used_lower].cpu().numpy(),atol=1e-6)
    np.savez_compressed(out/'motion.npz',**data,vertices=vertices,joints=joints)
    torch.save({key: item.cpu() for key,item in params.items()},out/'smplx_room.pth')
    print('wrist displacement cm',np.percentile(np.linalg.norm(joints[:,20:22]-old_joints[:,20:22].cpu().numpy(),axis=-1)*100,[50,95,100]))
