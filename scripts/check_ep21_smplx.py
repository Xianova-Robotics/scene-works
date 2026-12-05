"""Check an exported EP21 SMPL-X sequence in room metres and source image pixels."""
import argparse
from pathlib import Path

import numpy as np
import torch
from modiff.dataset.smpl_utils import get_smpl
from refine_ep21_hamer_wrists import body_rotations


def check(output_dir, hands):
    with np.load(output_dir/'motion.npz') as motion, np.load(hands) as observed:
        frames = motion['source_indices']
        np.testing.assert_array_equal(frames, np.arange(638))
        np.testing.assert_allclose(frames / 30, observed['timestamp_s'])
        assert float(motion['fps']) == 30 and observed['valid'].shape == (638,2)
        if 'hand_observed' in motion:
            np.testing.assert_array_equal(motion['hand_observed'], observed['valid'])
        np.testing.assert_array_equal(observed['side_names'], ['left', 'right'])

        verts, joints = motion['vertices'], motion['joints']
        scale = float(motion['body_scale'])
        params = torch.load(output_dir/'smplx_room.pth', map_location='cuda', weights_only=True)
        model = get_smpl().cuda()
        camera = motion['camera_rotation']
        np.testing.assert_allclose(np.linalg.det(camera), 1, atol=1e-5)
        np.testing.assert_allclose(camera.transpose(0,2,1) @ camera,
                                   np.broadcast_to(np.eye(3), camera.shape), atol=1e-5)
        assert scale > 0 and np.isfinite(verts).all() and np.isfinite(joints).all()
        with torch.inference_mode():
            neutral = model(betas=params['betas'][:1])
            height = float(neutral.vertices[0,:,1].max()-neutral.vertices[0,:,1].min()) * scale
            np.testing.assert_allclose(height, motion['standing_height_m'], atol=1e-5)
            torch.testing.assert_close(params['betas'], params['betas'][:1].expand_as(params['betas']))
            for i in range(0,len(frames),48):
                sl = slice(i,i+48)
                result = model(**{k:v[sl] for k,v in params.items()})
                np.testing.assert_allclose(result.vertices.cpu().numpy()*scale, verts[sl], atol=1e-5)
                np.testing.assert_allclose(result.joints.cpu().numpy()*scale, joints[sl], atol=1e-5)

        rest = neutral.joints[0].cpu().numpy()
        mount = (.5*(rest[23]+rest[24])-rest[15]+[0,.045,.036])*scale
        head = body_rotations({k:v.cpu() for k,v in params.items()},model)[15]
        head_error = np.linalg.norm(joints[:,15] + head@mount - motion['camera_xyz'],axis=1)
        median,p95 = np.percentile(head_error*100, [50,95])
        print(f'head mount to scene camera: median {median:.2f}, p95 {p95:.2f} cm')

        # K in the hand file maps its pseudo-depth back to source pixels.
        # The registered room camera uses a different focal length.
        xyz = observed['joints_camera'][:,:,0]
        uv = xyz[:,:,:2]/xyz[:,:,2:] * np.diag(observed['K'])[:2] + observed['K'][:2,2]
        xyz_room = (joints[:,20:22]-motion['camera_xyz'][:,None]) @ camera
        assert (xyz_room[:,:,2] > 0).all()
        uv_room = xyz_room[:,:,:2]/xyz_room[:,:,2:] * 154 + [176,128]
        error = np.linalg.norm(uv_room-uv,axis=-1)
        for lo,hi in ((0,559),(559,570),(570,638)):
            median,p95 = np.percentile(error[lo:hi][observed['valid'][lo:hi]], [50,95])
            print(f'frames {lo}–{hi-1}: wrist reprojection median {median:.2f}, p95 {p95:.2f} px')
        print(f'standing height {height:.4f} m; minimum mesh Z {verts[:,:,2].min():.4f} m')
        print(f'frame 596: wrist separation {np.linalg.norm(joints[596,20]-joints[596,21])*100:.2f} cm')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output_dir', type=Path)
    parser.add_argument('hands', type=Path)
    args = parser.parse_args()
    check(args.output_dir,args.hands)
