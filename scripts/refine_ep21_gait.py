"""Refit EP21 leg and support motion on the room-registered SMPL-X sequence."""
import argparse
from pathlib import Path

import numpy as np
import torch
from pytorch3d.transforms import axis_angle_to_matrix
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import LinearConstraint, minimize
from scipy.spatial.transform import Rotation
from modiff.dataset.smpl_utils import get_smpl

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--body-root', type=Path, default=root/'outputs/ep21-tray-transfer')
height_mode = parser.add_mutually_exclusive_group()
height_mode.add_argument('--fit-height', action='store_true', help='Estimate one body scale in scene coordinates.')
height_mode.add_argument('--height-cm', type=float, help='Set standing height in centimetres before refitting.')
args = parser.parse_args()
previous = args.body_root/'human'
if args.height_cm is not None and (not np.isfinite(args.height_cm) or args.height_cm <= 0):
    parser.error('--height-cm must be positive and finite')
calibrate = args.fit_height or args.height_cm is not None
output = previous.with_name('human-height' if calibrate else 'human-gait')
output.mkdir(exist_ok=True)
data = np.load(previous / 'motion.npz')
params = torch.load(previous / 'smplx_room.pth', weights_only=True, map_location='cuda')
model = get_smpl().cuda()
joints = data['joints']
n = len(joints)
clock = np.arange(n)/float(data['fps'])
pelvis = joints[:, 0].copy()
def smooth(x, sigma):
    return gaussian_filter1d(x, sigma, axis=0, mode='nearest')
def ease(x):
    x = np.clip(x, 0, 1)
    return x*x*(3-2*x)
def tensor(x):
    return torch.as_tensor(x, device='cuda', dtype=torch.float32)

# Separate a turn of the camera at the table from a change in travel direction.
# Heading follows the direction of progress during forward strides.
oldrot = params['global_orient'].cpu().numpy()
heading = np.unwrap(np.arctan2(-oldrot[:,1,0], -oldrot[:,0,0]))
velocity = np.gradient(smooth(pelvis[:,:2], 2.1), .1, axis=0)
travel = np.arctan2(-velocity[:,0], velocity[:,1])
delta = np.angle(np.exp(1j*(travel-heading)))
heading += smooth(np.clip(delta,-.65,.65) * ease((np.linalg.norm(velocity,axis=1)-.20)/.32) * ease((1.6-abs(delta))/.6), 1.2)
right = np.stack([np.cos(heading),np.sin(heading)],1)
front = np.stack([-right[:,1],right[:,0]],1)
base = oldrot.copy()
base[:,:2,0] = -right
base[:,:2,2] = front

# The wearer stays at the second table between depositing the first tray and
# lifting the stack, then stops again at the rack. Each swing has a finite duration.
bouts = [(0.57, 6.0, 10), (13.62, 18.25, 8)]
move = np.maximum.reduce([ease((clock-a+.25)/.35)*ease((b+.25-clock)/.35) for a,b,_ in bouts])
if calibrate:
    # The camera sits in front of the head. The old pelvis path also included
    # a 31 cm reach allowance, which pitched the whole torso forward in walking.
    advance = smooth(np.clip((np.linalg.norm(velocity,axis=1)-.18)/.29,0,1)*move, 2)
    pelvis[:,:2] += .155*advance[:,None]*front
schedule = []
for begin,end,count in bouts:
    beats = np.linspace(begin,end,count+1)
    if calibrate:
        elapsed = np.linspace(begin,end,150)
        speed = np.interp(elapsed,clock,np.linalg.norm(velocity,axis=1))
        turn_speed = np.interp(elapsed,clock,abs(np.gradient(heading,.1)))
        progress = np.cumsum(.42+speed+.15*turn_speed)
        beats = .40*beats + .60*np.interp(np.linspace(progress[0],progress[-1],count+1),progress,elapsed)
    for idx in range(count):
        schedule.append((idx%2, beats[idx]+.035, beats[idx+1]-.04))
anchor = smooth(pelvis[:,:2], 2.5)
stops = [(0,.57), (6,13.62), (18.25,clock[-1])]
for begin,end in stops:
    mask = (clock>=begin)&(clock<=end)
    center = np.median(anchor[mask], axis=0)
    weight = ease((clock-begin+.3)/.3)*ease((end+.3-clock)/.3)
    anchor += weight[:,None]*(center-anchor)

# Fit planted footprints jointly. The swing interpolation is linear in its two
# endpoints, so the across-body clearance constraints are linear in footprints.
plans = []
for side,sign in enumerate([-1,1]):
    steps = [(a,b) for s,a,b in schedule if s==side]
    basis = np.zeros((n,1+len(steps))); basis[:,0] = 1
    lift = np.zeros(n); pitch = np.zeros(n)
    for k,(a,b) in enumerate(steps):
        u = (clock-a)/(b-a)
        w = ease(u)
        basis[:,k] -= w
        basis[:,k+1] += w
        phase = np.clip(u,0,1)
        lift += .055*np.sin(phase*np.pi)**1.5
        # Toe push-off precedes swing. Heel strike ends with the sole rolling flat.
        pitch += .25*ease((clock-a+.14)/.14)*(1-ease((clock-a)/.18))
        pitch -= .14*ease((clock-b+.16)/.16)*(1-ease((clock-b)/.12))
    weights = basis**3
    reference = anchor+sign*(.104 if calibrate else .112)*right
    points = (weights.T@reference)/weights.sum(0)[:,None]
    yaw = (weights.T@heading)/weights.sum(0) + sign*(-1)*np.deg2rad(4)
    plans.append((basis,points,basis@yaw,lift,pitch))
B = np.column_stack([-plans[0][0],plans[1][0]])
C = (B[:,:,None]*right[:,None,:]).reshape(n,-1)
p0 = np.vstack([plans[0][1],plans[1][1]]).ravel()
res = minimize(lambda x: .5*np.sum((x-p0)**2), p0, jac=lambda x:x-p0,
               constraints=[LinearConstraint(C,.185,np.inf)], method='SLSQP',
               options={'ftol':1e-11,'maxiter':200})
assert res.success,res.message
rest = model(betas=params['betas'][:1])
r = rest.joints[0].detach().cpu().numpy()
verts = rest.vertices[0].detach().cpu().numpy()
labels = model.lbs_weights.argmax(1).cpu().numpy()
ankles = np.zeros((n,2,3)); foot_rot = np.zeros((n,2,3,3)); lifts=[]
offset = 0
for s,(basis,points,yaw,lift,pitch) in enumerate(plans):
    planted = basis@res.x.reshape(-1,2)[offset:offset+len(points)]
    offset += len(points)
    flat=base.copy()
    flat[:,:2,0]=-np.stack([np.cos(yaw),np.sin(yaw)],1)
    flat[:,:2,2]=np.stack([-np.sin(yaw),np.cos(yaw)],1)
    foot_rot[:,s] = flat@Rotation.from_rotvec(np.column_stack([pitch,np.zeros((n,2))])).as_matrix()
    rel = verts[np.isin(labels,[7+s,10+s])]-r[7+s]
    sole = rel[rel[:,1] < rel[:,1].min()+.033]
    # Pivot about the active heel or forefoot, including its horizontal displacement.
    pivot = np.stack([sole[sole[:,2].argmax()] if ang>=0 else sole[sole[:,2].argmin()] for ang in pitch])
    delta_pivot = ((flat-foot_rot[:,s])@pivot[...,None])[...,0]
    ankles[:,s,:2] = planted+delta_pivot[:,:2]
    ankles[:,s,2] = -(rel[None]@foot_rot[:,s].transpose(0,2,1))[:,:,2].min(axis=1)+lift
    lifts.append(lift)
lift = np.stack(lifts,1)
support_sign=(lift[:,0]-lift[:,1])/.055
pelvis[:,:2] += .022*right*support_sign[:,None]
# Reduce lateral pelvis drift while both feet support the reach at the table.
for a,b in [(6,13.62),(18.25,clock[-1]+1)]:
    w=ease((clock-a)/.35)*ease((b-clock)/.35)
    pelvis[:,:2] += .55*w[:,None]*(anchor-pelvis[:,:2])
# Use the stance leg's available extension to raise the pelvis during walking.
# Slight knee flexion leaves room for weight transfer on each support leg.
limit = []
for s in range(2):
    hip_offset = base@(r[1+s]-r[0])
    upper = np.linalg.norm(r[1+s]-r[4+s]); lower=np.linalg.norm(r[4+s]-r[7+s])
    flex = np.deg2rad(30-12*move)
    length2 = upper**2+lower**2+2*upper*lower*np.cos(flex)
    xy = pelvis[:,:2]+hip_offset[:,:2]-ankles[:,s,:2]
    limit.append(ankles[:,s,2]-hip_offset[:,2]+np.sqrt(np.maximum(length2-(xy*xy).sum(1),.01)))
pelvis[:,2] = smooth(np.min(limit,axis=0),.65)
# Fit the upper body back to its registered hands and head while changing hips.
old_local = params['body_pose']
restj = tensor(r[:55])
base_t, root_t = tensor(base), tensor(pelvis)
ankle_t, foot_t = tensor(ankles),tensor(foot_rot)
right_t = tensor(right); front_t=tensor(front)
parents = model.parents.tolist()
old_global = [params['global_orient']]
for j in range(1,22):
    old_global.append(old_global[parents[j]]@old_local[:,j-1])
old_wrists = torch.stack(old_global[20:22],1)
hand_target = tensor(joints[:,20:22])
head_target = tensor(joints[:,15])
angles = torch.zeros((n,21,3),device='cuda',requires_grad=True)
translation = torch.zeros((n,3),device='cuda',requires_grad=True)
neutral_height = float(np.ptp(verts[:,1]))
initial_scale = (args.height_cm/100)/neutral_height if args.height_cm is not None else (0.9 if calibrate else 1.0)
log_scale = tensor(np.log(initial_scale)).requires_grad_(args.fit_height)
if calibrate:
    camera = tensor(data['camera_xyz'])
    camera_rot = data['camera_rotation']
    camera_pitch = np.arcsin(np.clip(-camera_rot[:,2,2],-1,1))
    # The headset tilt and its small offset above and in front of the eyes
    # are approximate. Allow rotation at the neck to absorb camera pitch.
    mount = (r[23]+r[24])*.5-r[15]+np.array([0,.045,.036])
    mount_t = tensor(mount)
    head_pitch = np.clip(smooth(camera_pitch,1)-np.deg2rad(25),0,np.deg2rad(49))
    head_rot = tensor(base@Rotation.from_rotvec(np.column_stack([head_pitch,np.zeros((n,2))])).as_matrix())
    speed = np.linalg.norm(velocity,axis=1)
    walk_weight = tensor(move*ease((speed-.18)/.22))
    sole_offset = ankle_t[:,:,2]-tensor(lift)
up = tensor([0,0,1])
def forward():
    scale = log_scale.exp()
    local = old_local@axis_angle_to_matrix(angles)
    scaled_pelvis = root_t+translation+root_t[:,2:3]*(scale-1)*up
    P=[scaled_pelvis]; G=[base_t]
    for j in range(1,22):
        k=parents[j];P.append(P[k]+scale*(G[k]@(restj[j]-restj[k])));G.append(G[k]@local[:,j-1])
    return torch.stack(P,1),torch.stack(G,1),local
opt = torch.optim.Adam([dict(params=[angles,translation],lr=.024 if calibrate else .025),
                        dict(params=[log_scale],lr=.0035)])
for step in range(850 if calibrate else 640):
    P,G,local = forward()
    knees=P[:,4:6,:2]
    knee_width=((knees[:,1]-knees[:,0])*right_t).sum(-1)
    # Each knee tracks its own hip-to-ankle plane, with a small toe-out.
    track = knees-(.50*P[:,1:3,:2]+.50*P[:,7:9,:2])
    lateral=(track*right_t[:,None]).sum(-1)
    if calibrate:
        scale = log_scale.exp()
        goal_ankles = torch.cat([ankle_t[:,:,:2],(sole_offset*(scale-1)+ankle_t[:,:,2])[...,None]],dim=-1)
        mounted_camera = P[:,15]+scale*(G[:,15]@mount_t)
        camera_error = mounted_camera-camera
        torso = P[:,12]-P[:,0]
        upright = torso[:,:2]-.047*front_t
        loss=23*camera_error[:,:2].square().mean()+28*camera_error[:,2].square().mean()
        loss+=.63*(G[:,15]-head_rot).square().mean()+34*(walk_weight[:,None]*upright.square()).mean()
        loss+=.17*(log_scale-np.log(.94)).square()
    else:
        goal_ankles = ankle_t
        loss=6*(P[:,15]-head_target).square().mean()
    loss+=(145 if calibrate else 100)*(P[:,7:9]-goal_ankles).square().mean()
    loss+=2*(G[:,7:9]-foot_t).square().mean()+1.5*(G[:,10:12]-foot_t).square().mean()
    loss+=(95 if calibrate else 90)*(P[:,20:22]-hand_target).square().mean()
    loss+=1.6*(G[:,20:22]-old_wrists).square().mean()
    loss+=5*(lateral-tensor([-.013,.013])).square().mean()+15*torch.relu(.165-knee_width).square().mean()+3*torch.relu(.025-(track*front_t[:,None]).sum(-1)).square().mean()
    loss+=8*translation.square().mean()+15*translation[:,2].square().mean()+.018*angles.square().mean()+.055*angles.diff(dim=0).square().mean()+.012*angles.diff(n=2,dim=0).square().mean()
    opt.zero_grad();loss.backward();opt.step()
with torch.no_grad():
    P,G,local=forward()
    scale = log_scale.exp().item()
    params.update(global_orient=base_t,body_pose=local,transl=P[:,0]/scale-restj[0])
    fitted=model(**params)
    result={k:data[k] for k in data.files if k not in ('vertices','joints')}
    result.update(vertices=fitted.vertices.cpu().numpy()*scale,joints=fitted.joints.cpu().numpy()*scale)
    if calibrate:
        result.update(body_scale=np.array(scale),standing_height_m=np.array(neutral_height*scale))
        mounted_camera = P[:,15]+scale*(G[:,15]@mount_t)
        camera_error = (mounted_camera-camera).norm(dim=-1).cpu().numpy()
        print('uniform body scale',scale,'neutral standing height m',neutral_height*scale)
        print('head mount error cm',np.percentile(camera_error*100,[50,95,100]))
    assert np.isfinite(result['vertices']).all()
    np.savez_compressed(output/'motion.npz',**result)
    torch.save({k:v.cpu() for k,v in params.items()},output/'smplx_room.pth')
    print('wrist displacement cm',np.percentile((P[:,20:22]-hand_target).norm(dim=-1).cpu()*100,[50,95,100]))
