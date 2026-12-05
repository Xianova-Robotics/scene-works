"""Jointly fit contact timing, footsteps and SMPL-X motion for EP21."""
import argparse
from pathlib import Path
import json

import numpy as np
import torch
from pxr import Usd, UsdSkel
from pytorch3d.transforms import axis_angle_to_matrix
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--body-root', type=Path, default=ROOT/'outputs/ep21-tray-transfer')
PREVIOUS = parser.parse_args().body_root/'human-posture'
OUT = PREVIOUS.with_name('human-joint')
OUT.mkdir(exist_ok=True)
from modiff.dataset.smpl_utils import get_smpl

def tensor(x):
    return torch.as_tensor(x, device='cuda', dtype=torch.float32)
def variable(shape):
    return torch.zeros(shape, device='cuda', requires_grad=True)
def smoothstep(x):
    u = x.clamp(0,1)
    return u.square()*(3-2*u)
def periodic_sample(table,phase):
    sample = phase.remainder(1)*len(table)
    idx = sample.floor().long()
    return table[idx%len(table)]*(1-sample+idx)+table[(idx+1)%len(table)]*(sample-idx)

def walking_reference():
    path = next((ROOT/'.runtime/isaac-host/sim/extscache').glob('*/data/rigs/Human/assets/walk.skelanim.usd'))
    stage = Usd.Stage.Open(str(path))
    animation = UsdSkel.Animation(next(p for p in stage.Traverse() if p.GetTypeName()=='SkelAnimation'))
    names = animation.GetJointsAttr().Get()
    topology = UsdSkel.Topology(names)
    ids = [list(str(x).split('/')[-1] for x in names).index('L_'+suffix) for suffix in ('UpLeg','LoLeg','Ankle')]
    angles=[]
    for i in range(40):
        transforms=UsdSkel.ConcatJointTransforms(topology,animation.GetTransforms(11+i))
        hip,knee,ankle=np.asarray(transforms)[ids,3,:3]
        a,b=knee-hip,ankle-knee
        angles.append(np.arccos(np.clip(a@b/np.linalg.norm(a)/np.linalg.norm(b),-1,1)))
    return tensor(angles)

# Original 352 x 256 image coordinates. A single shoe with ambiguous identity
# is matched to the closer prediction. Held-out marks are used only for reporting.
marks=[(30,-1,200,211),(45,-1,178,223),(105,-1,159,244),(135,-1,156,226),
       (453,-1,178,219),(480,0,143,231),(480,1,183,216),(495,-1,173,230),
       (510,-1,149,194),(525,-1,151,223),(540,0,152,212),(540,1,184,209),
       (555,0,154,207),(555,1,187,204),(570,0,153,193),(570,1,185,192),
       (600,0,150,192),(600,1,182,191)]
sample_idx,side,uvx,uvy=np.array(marks).T
held=np.isin(sample_idx,[105,453,555,600])
fit_mask=torch.as_tensor(~held,device='cuda')
uv=tensor(np.column_stack([uvx,uvy]));idx=torch.as_tensor(sample_idx//3,device='cuda')
with np.load(PREVIOUS/'motion.npz') as a:
    data={k:a[k] for k in a.files if k not in ('vertices','joints')}
    J=tensor(a['joints'][:,:55])
p=torch.load(PREVIOUS/'smplx_room.pth',map_location='cuda',weights_only=True)
scale=float(data['body_scale']);md=get_smpl().cuda()
with torch.no_grad():
    neutral=md(betas=p['betas'][:1])
    rest=neutral.joints[0,:55]*scale
    mesh=neutral.vertices[0]*scale
    labels=md.lbs_weights.argmax(1)
n=len(J);time=tensor(np.arange(n)/float(data['fps']))
R0=p['global_orient'];old_pose=p['body_pose'];parents=md.parents.tolist()
def fk(root,rotation,local):
    pos=[root];rot=[rotation]
    for k in range(1,22):
        par=parents[k]
        pos.append(pos[par]+rot[par]@(rest[k]-rest[par]))
        rot.append(rot[par]@local[:,k-1])
    return torch.stack(pos,1),torch.stack(rot,1)
_,old_R=fk(J[:,0],R0,old_pose)
toe=[];soles=[]
for s in (0,1):
    foot=mesh[(labels==7+s)|(labels==10+s)]
    low=foot[foot[:,1]<foot[:,1].min()+.026]
    toe.append(low[low[:,2].argmax()]-rest[10+s])
    sole_points=[]
    for joint in (7+s,10+s):
        points=mesh[labels==joint]
        sole_points.append(points[points[:,1]<foot[:,1].min()+.045]-rest[joint])
    soles.append(sole_points)
toe=torch.stack(toe)
camera=tensor(data['camera_xyz']);view=tensor(data['camera_rotation'])
mount=(rest[23]+rest[24])*.5-rest[15]+scale*tensor([0,.045,.036])
def image_error(pos,rot):
    shoe=pos[:,10:12]+(rot[:,10:12]@(toe+tensor([0,.012,.015])).unsqueeze(-1)).squeeze(-1)
    xyz=(shoe[idx]-camera[idx,None])@view[idx]
    pred=154*xyz[:,:,:2]/xyz[:,:,2:].clamp_min(.1)+tensor([176,128])
    dist=(pred-uv[:,None]).norm(dim=-1)
    return torch.where(torch.as_tensor(side<0,device='cuda'),dist.min(1).values,
                       dist[torch.arange(len(side),device='cuda'),np.maximum(side,0)])

# Only the travel intervals, alternating foot identities and step count are
# initialized by hand. Durations are positive and sum to the interval length.
bouts=[(.57,6.02,10),(13.62,18.27,8)]
velocity=np.linalg.norm(np.gradient(gaussian_filter1d(J[:,0,:2].cpu().numpy(),2,axis=0),.1,axis=0),axis=1)
t=time.cpu().numpy()
initial=[];events=[];edges=[]
for b,(begin,end,count) in enumerate(bouts):
    x=np.linspace(begin,end,160);arc=np.cumsum(.65+np.interp(x,t,velocity))
    times=.5*np.linspace(begin,end,count+1)+.5*np.interp(np.linspace(arc[0],arc[-1],count+1),arc,x)
    initial.append(tensor(np.diff(times)));edges.extend(zip(times[:-1],times[1:]))
    events.extend([k%2 for k in range(count)])
events=np.array(events);edges=np.array(edges);num=len(events)
timing=variable((num,));flight=variable((num,));clearance=variable((num,))
footprint=variable((2,1+num//2,2));foot_heading=variable((2,1+num//2))
turn=np.unwrap(np.arctan2(-R0[:,1,0].cpu(),-R0[:,0,0].cpu()))
anchors=[];yaw0=[]
for s in (0,1):
    e=edges[events==s]
    mids=np.r_[e[0,0]*.5, (e[:-1,1]+e[1:,0])*.5, (e[-1,1]+t[-1])*.5]
    ii=np.clip(np.round(mids*10).astype(int),0,n-1)
    anchors.append(J[ii,7+s,:2]);yaw0.append(turn[ii]+np.deg2rad(4)*(1-2*s))
anchors=torch.stack(anchors);yaw0=tensor(np.asarray(yaw0))
ref=walking_reference()
def targets():
    times=[];phase=[];shift=0
    for (a,b,m),dur in zip(bouts,initial):
        widths=torch.softmax(dur.log()+.5*timing[shift:shift+m].tanh(),0)*(b-a)
        stops=a+widths.cumsum(0);starts=torch.cat([tensor([a]),stops[:-1]])
        times.append(torch.stack([starts,stops],1))
        phase.append(((time[:,None]-starts)/widths).clamp(0,1).sum(1)*.5)
        shift+=m
    intervals=torch.cat(times)
    width=intervals[:,1]-intervals[:,0]
    margin=width*(.07+.09*flight.sigmoid())
    v=((time[:,None]-intervals[:,0]-margin)/(width-2*margin)).clamp(0,1)
    w=smoothstep(v);swing=torch.sin(np.pi*v).clamp_min(0)
    xy=[];angle=[];lift=[];roll=[];support=[]
    for s in (0,1):
        use=events==s;ws=w[:,use]
        points=anchors[s]+.24*footprint[s].tanh()
        yaw=yaw0[s]+.55*foot_heading[s].tanh()
        xy.append(points[:1]+ws@points.diff(dim=0));angle.append(yaw[0]+ws@yaw.diff())
        lift.append((swing[:,use].pow(1.6)* (.046+.032*clearance[use].tanh())).sum(1))
        u=v[:,use]
        roll.append((swing[:,use]*(.40*(1-u)-.23*u)).sum(1))
        support.append(1-swing[:,use].sum(1))
    return (torch.stack(xy,1),torch.stack(angle,1),torch.stack(lift,1),
            torch.stack(roll,1),torch.stack(support,1),sum(phase),intervals)

pose_delta=variable((n,21,3));root_delta=variable((n,3));pelvis_rot=variable((n,3))
groups=[{'params':[pose_delta,root_delta,pelvis_rot],'lr':.018},
        {'params':[timing,flight,clearance,footprint,foot_heading],'lr':.018}]
opt=torch.optim.Adam(groups)
up=tensor([0,0,1])
move=sum(smoothstep((time-a)/.38)*smoothstep((b-time)/.38) for a,b,_ in bouts)
travel=tensor(np.clip(velocity/.55,.20,1))*move
initial_error=image_error(J,old_R).detach().cpu().numpy()
for step in range(825):
    xy,yaw,lift,pitch,support,phase,intervals=targets()
    base=R0@axis_angle_to_matrix(.24*pelvis_rot.tanh())
    root=J[:,0]+root_delta
    local=old_pose@axis_angle_to_matrix(pose_delta)
    P,G=fk(root,base,local)
    right=-base[:,:,0];fore=base[:,:,2]
    foot_r=torch.stack([yaw.cos(),yaw.sin(),yaw*0],-1)
    foot_f=torch.cross(up.expand_as(foot_r),foot_r,dim=-1)
    flat=torch.stack([-foot_r,up.expand_as(foot_r),foot_f],-1)
    foot_R=flat@axis_angle_to_matrix(torch.stack([pitch,pitch*0,pitch*0],-1))
    lowest=torch.stack([torch.stack([
        P[:,joint,2]+(G[:,joint,2]@points.T).amin(dim=-1)
        for joint,points in zip((7+s,10+s),soles[s])],1).amin(dim=1)
        for s in (0,1)],1)
    heel_floor=lowest-lift
    knee=P[:,4:6];hip=P[:,1:3];ankle=P[:,7:9]
    a=torch.nn.functional.normalize(knee-hip,dim=-1);b=torch.nn.functional.normalize(ankle-knee,dim=-1)
    knee_angle=torch.atan2(torch.cross(a,b,dim=-1).norm(dim=-1),(a*b).sum(-1))
    # The reference starts at left toe-off. Time warp both legs with the fitted beats.
    flex=torch.stack([periodic_sample(ref,phase),periodic_sample(ref,phase+.5)],1)
    flex=.15+.78*flex*travel[:,None]
    midpoint=xy.mean(1)
    lateral=((root[:,:2]-midpoint)*right[:,:2]).sum(1)
    transfer=.042*(support[:,1]-support[:,0])*move
    knee_line=knee-(hip+ankle)*.5
    knee_side=(knee_line*foot_r).sum(-1)
    foot_width=((ankle[:,1]-ankle[:,0])*right).sum(-1)
    cam_error=P[:,15]+G[:,15]@mount-camera
    pix=image_error(P,G)
    loss=160*(ankle[:,:,:2]-xy).square().mean()+230*heel_floor.square().mean()
    loss+=3*(G[:,7:9]-foot_R).square().mean()+1.8*(G[:,10:12]-foot_R).square().mean()
    loss+=.75*(travel[:,None]*(knee_angle-flex).square()).mean()+16*(lateral-transfer).square().mean()
    loss+=90*torch.relu(.16-foot_width).square().mean()+6*(knee_side-tensor([-.009,.009])).square().mean()
    knee_width=((knee[:,1]-knee[:,0])*right).sum(-1)
    loss+=190*torch.relu(.168-knee_width).square().mean()
    loss+=.22*torch.nn.functional.smooth_l1_loss(pix[fit_mask]/35,torch.zeros_like(pix[fit_mask]),beta=.32)
    loss+=100*(P[:,20:22]-J[:,20:22]).square().mean()+1.6*(G[:,20:22]-old_R[:,20:22]).square().mean()
    loss+=.9*(G[:,15]-old_R[:,15]).square().mean()+.75*(G[:,12]-old_R[:,12]).square().mean()
    loss+=3*torch.nn.functional.huber_loss(cam_error,torch.zeros_like(cam_error),delta=.05)
    loss+=4*(P[:,12]-J[:,12]).square().mean()+15*((P[:,17,2]-P[:,16,2])**2).mean()
    loss+=7*(((P[:,15]-P[:,16:18].mean(1))*right).sum(-1)**2).mean()
    loss+=1.7*root_delta.square().mean()+.40*pelvis_rot.square().mean()+.025*pose_delta.square().mean()
    loss+=.10*pose_delta.diff(dim=0).square().mean()+.065*pose_delta.diff(n=2,dim=0).square().mean()
    loss+=4*root_delta.diff(n=2,dim=0).square().mean()+.035*timing.square().mean()+.015*footprint.square().mean()
    opt.zero_grad();loss.backward();opt.step()
    if step==600:
        for g in opt.param_groups:g['lr']*=.3
with torch.no_grad():
    xy,yaw,lift,pitch,support,phase,intervals=targets()
    local=old_pose@axis_angle_to_matrix(pose_delta)
    rotation=R0@axis_angle_to_matrix(.24*pelvis_rot.tanh())
    root=J[:,0]+root_delta;P,G=fk(root,rotation,local)
    p.update(body_pose=local,global_orient=rotation,transl=(root-rest[0])/scale)
    fitted=md(**p);j=fitted.joints.cpu().numpy()*scale;v=fitted.vertices.cpu().numpy()*scale
    assert np.isfinite(v).all()
    torch.testing.assert_close(tensor(j[:,:22]),P,atol=1e-5,rtol=1e-5)
    err=image_error(P,G).cpu().numpy()
    report={'frames':n,'initial_steps_s':edges.tolist(),'steps_s':intervals.cpu().tolist(),'swing_side':events.tolist(),
            'shoe_marks_original_frame_side_xy':marks,'heldout_original_frames':[105,453,555,600],
            'fit_px_before_after':[float(np.median(q[~held])) for q in (initial_error,err)],
            'heldout_px_before_after':[float(np.median(q[held])) for q in (initial_error,err)],
            'wrist_displacement_cm_p50_p95':np.percentile((P[:,20:22]-J[:,20:22]).norm(dim=-1).cpu().numpy()*100,[50,95]).tolist()}
    print(json.dumps({k:report[k] for k in list(report)[-3:]}),flush=True)
    (OUT/'fit_report.json').write_text(json.dumps(report,indent=2))
    np.savez_compressed(OUT/'motion.npz',**data,vertices=v,joints=j,support=support.cpu().numpy())
    torch.save({k:x.cpu() for k,x in p.items()},OUT/'smplx_room.pth')
