"""Fit both arm chains against HaMeR wrist rays after the final tray release."""
import argparse
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from modiff.dataset.smpl_utils import get_smpl
from ep21_joint_limits import JOINT_BOUNDS
from pytorch3d.transforms import euler_angles_to_matrix

def gpu(a):
    return torch.as_tensor(a, dtype=torch.float32, device='cuda')


def body_rotations(params, model):
    world = [np.asarray(params['global_orient'])]
    body = np.asarray(params['body_pose'])
    for joint in range(1, 22):
        world.append(world[model.parents[joint].item()] @ body[:, joint-1])
    return world


def refine_release(p, j, verts, camera, eye, h, model, rest, scale):
    """Update arm rotations, joints and vertices in place after EP21 set-down."""
    xyz = h['joints_camera'][:,:,0]
    uv = xyz[:,:,:2]/xyz[:,:,2:] * np.diag(h['K'])[:2] + h['K'][:2,2]
    for side, valid in enumerate(h['valid'].T):
        # Interpolate only the target ray while this wrist is occluded.
        missing = np.flatnonzero(~valid)
        for axis in range(2):
            uv[missing,side,axis] = np.interp(missing, np.flatnonzero(valid), uv[valid,side,axis])
    world = body_rotations(p, model)
    body = p['body_pose'].numpy()
    # The final transfer in fit_body.py ends on source frame 558. Cross-fade
    # the positional target during the first ten frames following set-down.
    start = 558
    region = slice(start,None)
    fixed_joints = j[start+1:,:18].copy()
    weight = np.clip((np.arange(len(j))-start)/10,0,1)
    weight = (weight*weight*(3-2*weight))[region]

    for s in range(2):
        shoulder, elbow, wrist = [i+s for i in (16,18,20)]
        ids = [shoulder-1, elbow-1, wrist-1]
        local = body[region][:,ids]
        initial = np.stack([Rotation.from_matrix(local[:,i]).as_euler('xyz') for i in range(3)],axis=1)
        bounds = gpu(np.deg2rad([JOINT_BOUNDS[k] for k in (shoulder, elbow, wrist)]))
        prior = gpu(initial)
        mid = bounds.mean(1)
        radius = (bounds[:,1]-bounds[:,0])/2
        u = torch.atanh(((prior-mid)/radius).clamp(-.9999,.9999)).requires_grad_()
        parent = gpu(world[model.parents[shoulder].item()][region])
        sh = gpu(j[region,shoulder])
        old_w = j[region,wrist]
        cam = camera[region]
        old_cam = np.einsum('ni,nij->nj',old_w-eye[region],cam)
        # Reproject with the two distinct intrinsic matrices used by the exporter
        # and the room camera. Scene wrist depth remains a soft, metric prior.
        original_uv = old_cam[:,:2]/old_cam[:,2:]*154 + [176,128]
        goal = gpu(((uv[region,s]-original_uv)*weight[:,None]+original_uv-[176,128])/154)
        zref = gpu(old_cam[:,2])
        goal_rot = gpu(world[wrist][region])
        elbow_ref = gpu(j[region,elbow])
        upper = gpu(rest[elbow]-rest[shoulder])
        fore = gpu(rest[wrist]-rest[elbow])
        camera_inv = gpu(cam.transpose(0,2,1))
        origin = gpu(eye[region])
        def evaluate():
            angles = mid+radius*u.tanh()
            loc = euler_angles_to_matrix(angles.flip(-1),'ZYX')
            upper_rot = parent@loc[:,0]
            fore_rot = upper_rot@loc[:,1]
            e = sh + upper_rot@upper
            w = e + fore_rot@fore
            return angles,loc,e,w,fore_rot@loc[:,2]
        opt = torch.optim.Adam([u],lr=.045)
        for it in range(950):
            a,loc,e,w,r = evaluate()
            v = (camera_inv@(w-origin).unsqueeze(-1)).squeeze(-1)
            loss = 40*(v[:,:2]/v[:,2:]-goal).square().mean()+10*(v[:,2]-zref).square().mean()
            loss += .34*(r-goal_rot).square().mean()+.15*(e-elbow_ref).square().mean()
            loss += .004*(a-prior).square().mean()+.09*a.diff(n=2,dim=0).square().mean()
            loss += 2*(a[0]-prior[0]).square().mean()
            opt.zero_grad();loss.backward();opt.step()
            if it==650:
                opt.param_groups[0]['lr'] = .015
        with torch.no_grad():
            _,loc,_,_,_ = evaluate()
            body[start+1:,ids] = loc[1:].cpu().numpy()

    with torch.no_grad():
        for i in range(start+1,len(j),32):
            sl = slice(i,min(i+32,len(j)))
            result = model(**{k:v[sl].cuda() for k,v in p.items()})
            j[sl] = result.joints.cpu().numpy()*scale
            verts[sl] = result.vertices.cpu().numpy()*scale
    assert np.isfinite(verts[start+1:]).all() and np.max(abs(j[start+1:,:18]-fixed_joints)) < .0001


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    default_src = root/'outputs/ep21-tray-transfer/human-hamer'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=default_src)
    parser.add_argument('--hands', type=Path, default=root/'outputs/ep21-hand-pose/hamer_pose.npz')
    parser.add_argument('--output-dir', type=Path, default=default_src.with_name('human-hamer-wrists'))
    args = parser.parse_args()
    src = args.input_dir
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    h = np.load(args.hands)
    m = np.load(src/'motion.npz')
    p = torch.load(src/'smplx_room.pth', weights_only=True)
    j = m['joints']
    camera = m['camera_rotation']
    eye = m['camera_xyz']
    assert h['valid'].all() and np.allclose(h['timestamp_s']*30, m['source_indices'])
    assert h['side_names'].tolist() == ['left','right']
    scale = float(m['body_scale'])
    model = get_smpl().cuda()
    with torch.no_grad():
        rest = model(betas=p['betas'][:1].cuda()).joints[0].cpu().numpy()*scale
    verts = m['vertices']
    refine_release(p, j, verts, camera, eye, h, model, rest, scale)
    data = {k:m[k] for k in m.files if k not in ('vertices','joints')}
    np.savez_compressed(out/'motion.npz',**data,joints=j,vertices=verts)
    torch.save(p,out/'smplx_room.pth')
