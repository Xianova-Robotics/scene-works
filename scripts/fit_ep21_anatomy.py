"""Reconstruct EP21 joint rotations from a neutral anatomical chain and room targets."""
import argparse
from pathlib import Path
from ep21_joint_limits import JOINT_BOUNDS, rotation_matrix
import json
import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from pytorch3d.transforms import axis_angle_to_matrix
from modiff.dataset.smpl_utils import get_smpl

ROOT = Path(__file__).resolve().parents[1]
source = ROOT/'outputs/ep21-tray-transfer/human-joint'
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--body-root', type=Path, default=source.parent)
parser.add_argument('--output-dir', type=Path)
args = parser.parse_args()
source = args.body_root/'human-joint'
dest = args.output_dir or args.body_root/'human-anatomy'
dest.mkdir(parents=True, exist_ok=True)

def gpu(x):
    return torch.as_tensor(x,device='cuda',dtype=torch.float32)

with np.load(source/'motion.npz') as motion:
    data={k:motion[k] for k in motion.files if k not in ('vertices','joints')}
    old_joints=gpu(motion['joints'][:,:55])
params=torch.load(source/'smplx_room.pth',map_location='cuda',weights_only=True)
model=get_smpl().cuda()
scale=float(data['body_scale'])
with torch.no_grad():
    neutral=model(betas=params['betas'][:1])
    rest=neutral.joints[0,:55]*scale
    verts=neutral.vertices[0]*scale
    labels=model.lbs_weights.argmax(1)
old_root=old_joints[:,0]
old_base=params['global_orient']
parents=model.parents.tolist()
def skeleton(root,base,local):
    P=[root];G=[base]
    for k in range(1,22):
        parent=parents[k]
        P.append(P[parent]+G[parent]@(rest[k]-rest[parent]))
        G.append(G[parent]@local[:,k-1])
    return torch.stack(P,1),torch.stack(G,1)

_,old_rot=skeleton(old_root,old_base,params['body_pose'])
n=len(old_root)
# Use bounded anatomical rotations, expressed in the T-pose joint axes.
# Y is up and Z is forward. X flexes the knee. Elbow flexion has opposite
# signs on the mirrored arms. Twist is applied before the flexion rotation.
limits=gpu(np.deg2rad(np.array([JOINT_BOUNDS[k] for k in range(1,22)])))
mid=limits.mean(1);radius=(limits[:,1]-limits[:,0])*.5
# Initial leg swing and heel pitch can be taken from the previous contacts;
# rebuild the redundant spine and arm rotations from a neutral, forward reach.
start=np.zeros((n,21,3))
for k in (1,2,4,5,7,8,10,11):
    start[:,k-1]=Rotation.from_matrix(params['body_pose'][:,k-1].cpu().numpy()).as_euler('xyz')
for k,val in {3:[6,0,0],6:[6,0,0],9:[5,0,0],12:[8,0,0],15:[15,0,0],
              16:[0,-20,-57],17:[0,20,57],18:[0,-65,0],19:[0,65,0]}.items():
    start[:,k-1]=np.deg2rad(val)
u=torch.atanh(((gpu(start)-mid)/radius).clamp(-.90,.90)).requires_grad_()
root_adjust=torch.zeros((n,3),device='cuda',requires_grad=True)
base_adjust=torch.zeros_like(root_adjust,requires_grad=True)
def forward():
    angles=mid+radius*u.tanh()
    local=rotation_matrix(angles)
    base=old_base@axis_angle_to_matrix(base_adjust.tanh()*gpu([.15,.40,.14]))
    root=old_root+root_adjust
    P,G=skeleton(root,base,local)
    return angles,local,base,P,G

right=-old_base[:,:2,0].cpu().numpy()
yaw=np.unwrap(np.arctan2(right[:,1],right[:,0]))
# Average orientation while a foot is supporting weight. The toe may still
# pivot on a turn but should not remain pointed along the previous corridor.
support=data['support']
foot_yaws=[]
for s in (0,1):
    weight=.15+support[:,s]**3
    heading=gaussian_filter1d(yaw*weight,2)/gaussian_filter1d(weight,2)
    foot_yaws.append(heading+(1-2*s)*np.deg2rad(5))
foot_yaws=gpu(np.column_stack(foot_yaws))
heading=torch.stack([-foot_yaws.sin(),foot_yaws.cos(),foot_yaws*0],-1)
sole=[]
for side in (0,1):
    mask=(labels==7+side)|(labels==10+side)
    bottom=verts[mask,1].min()
    sole.append([verts[(labels==k)&(verts[:,1]<bottom+.042)]-rest[k] for k in (7+side,10+side)])
def foot_floor(P,G):
    return torch.stack([torch.stack([P[:,k,2]+(G[:,k,2]@points.T).amin(-1)
                           for k,points in zip((7+s,10+s),sole[s])],1).amin(1) for s in (0,1)],1)
floor_target=foot_floor(old_joints,old_rot).detach()
# Rock over the rear toe at push-off and then over the leading heel at
# landing. Rotate about the point on the floor to avoid sliding that point.
steps=json.loads((source/'fit_report.json').read_text())
t=np.arange(n)/float(data['fps'])
pitch=np.zeros((n,2))
def ease(u):
    u=np.clip(u,0,1)
    return u*u*(3-2*u)
for side,(a,b) in zip(steps['swing_side'],steps['steps_s']):
    duration=b-a
    pitch[:,side]+=.48*ease((t-a+.14)/.17)*(1-ease((t-a-.03)/(.48*duration)))
    pitch[:,side]-=.22*ease((t-b+.16)/.14)*(1-ease((t-b+.02)/.13))
pitch=gpu(pitch)
flat=torch.stack([
    torch.stack([-foot_yaws.cos(),-foot_yaws.sin(),foot_yaws*0],-1),
    gpu([0,0,1]).expand(n,2,3),heading],-1)
rolled=flat@axis_angle_to_matrix(torch.stack([pitch,pitch*0,pitch*0],-1))
ankle_goal=old_joints[:,7:9].clone()
for side in (0,1):
    points=torch.cat([points+rest[j]-rest[7+side] for j,points in zip((7+side,10+side),sole[side])])
    bottom=points[points[:,1]<points[:,1].min()+.03]
    pivot=torch.where((pitch[:,side]>=0)[:,None],bottom[bottom[:,2].argmax()],bottom[bottom[:,2].argmin()])
    correction=((flat[:,side]-rolled[:,side])@pivot[...,None]).squeeze(-1)
    ankle_goal[:,side,:2]+=correction[:,:2]
    ankle_goal[:,side,2]=floor_target[:,side]-(rolled[:,side,2]@points.T).amin(1)
cam=gpu(data['camera_xyz'])
mount=(rest[23]+rest[24])*.5-rest[15]+scale*gpu([0,.045,.036])
opt=torch.optim.Adam([u,root_adjust,base_adjust],lr=.027)
for i in range(1200):
    angles,local,base,P,G=forward()
    # High-confidence room targets. Preserve the bilateral grip and contact
    # phase while letting the torso reorient and the shoulders articulate.
    loss=140*(P[:,20:22]-old_joints[:,20:22]).square().mean()
    loss+=1.1*(G[:,20:22]-old_rot[:,20:22]).square().mean()
    loss+=135*(P[:,7:9]-ankle_goal).square().mean()
    loss+=240*(foot_floor(P,G)-floor_target).square().mean()
    foot_forward=G[:,10:12,:2,2]
    loss+=.92*(torch.nn.functional.normalize(foot_forward,dim=-1)-heading[:,:,:2]).square().mean()
    loss+=1.5*(G[:,10:12]-rolled).square().mean()+1.2*(G[:,7:9]-rolled).square().mean()
    loss+=1.4*(P[:,4:6]-old_joints[:,4:6]).square().mean()
    # Opposing spine rotations can cancel at the head while severely deforming
    # the mesh. Penalize both local excursions and reversals at adjacent levels.
    spine=angles[:,[2,5,8]]
    loss+=.17*spine.square().mean()+.85*spine.diff(dim=1).square().mean()
    loss+=.29*angles[:,[12,13]].square().mean()+.09*angles[:,[11,14],1:].square().mean()
    shoulder=P[:,16]-P[:,17]
    gaze=G[:,15,:,2]
    loss+=16*shoulder[:,2].square().mean()+.80*(gaze-old_rot[:,15,:,2]).square().mean()
    # Keep shoulder line approximately square to the direction of the grip.
    grip_line=torch.nn.functional.normalize(old_joints[:,20,:2]-old_joints[:,21,:2],dim=-1)
    shoulder_dir=torch.nn.functional.normalize(shoulder[:,:2],dim=-1)
    loss+=.33*(shoulder_dir-grip_line).square().mean()
    chest_offset=((P[:,12]-P[:,0])*base[:,:,0]).sum(-1)
    loss+=8*chest_offset.square().mean()
    loss+=2.4*torch.nn.functional.huber_loss(P[:,15]+G[:,15]@mount,cam,delta=.055)
    loss+=2.0*(P[:,15]-old_joints[:,15]).square().mean()+3*root_adjust.square().mean()
    loss+=.12*base_adjust.square().mean()+.07*angles.diff(dim=0).square().mean()
    loss+=.09*angles.diff(n=2,dim=0).square().mean()+9*root_adjust.diff(n=2,dim=0).square().mean()
    opt.zero_grad();loss.backward();opt.step()
    if i==900:
        for group in opt.param_groups:group['lr']*=.35
with torch.no_grad():
    angles,local,base,P,G=forward()
    params.update(body_pose=local,global_orient=base,transl=(P[:,0]-rest[0])/scale)
    fitted=model(**params)
    j=fitted.joints.cpu().numpy()*scale;v=fitted.vertices.cpu().numpy()*scale
    assert np.isfinite(v).all()
    np.savez_compressed(dest/'motion.npz',**data,joints=j,vertices=v)
    torch.save({k:x.cpu() for k,x in params.items()},dest/'smplx_room.pth')
    print('wrist cm',np.percentile((P[:,20:22]-old_joints[:,20:22]).norm(dim=-1).cpu()*100,[50,95,100]))
