from pathlib import Path
import os,sys,json,argparse
import numpy as np,torch
from scipy.spatial.transform import Rotation as R
from scipy.ndimage import gaussian_filter1d as gauss
from scipy.interpolate import PchipInterpolator
from pytorch3d.transforms import axis_angle_to_matrix
wk=Path(__file__).resolve().parent;root=wk.parents[2];repo=root/'.runtime/EgoMo3R';sys.path.insert(0,str(repo))
from modiff.dataset.smpl_utils import get_smpl
def sm(v,s):return gauss(v,s,axis=0,mode='nearest')
def unit(a):return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1.e-8)
def basis(a,b):
 x=unit(a);z=unit(np.cross(x,b));return np.stack([x,np.cross(z,x),z],-1)
def ts(a):return torch.as_tensor(a,dtype=torch.float32,device='cuda')
def smoothstep(x):
 x=np.clip(x,0,1);return x*x*(3-2*x)
parser = argparse.ArgumentParser(description="Fit EP21 body from scene cameras and EgoMo3R priors")
parser.add_argument('--body-root', type=Path, default=root/'outputs/ep21-tray-transfer')
parser.add_argument('--camera', type=Path, default=wk/'trackedcam.npz')
parser.add_argument('--hands', type=Path, help='Temporal HaMeR NPZ from the same EP21 video')
args = parser.parse_args()
out = args.body_root/'human'
out.mkdir(parents=True, exist_ok=True)
cam=np.load(args.camera);eye,view=cam['pos'],cam['rot'];n=len(eye);raw=np.arange(n)*3
if args.hands:
 from scipy.spatial.transform import Slerp
 with np.load(args.hands) as hand:
  np.testing.assert_allclose(hand['timestamp_s'], np.arange(638)/30)
  np.testing.assert_array_equal(hand['side_names'], ['left','right'])
  joints = np.empty((n,2,21,3))
  fingers = np.empty((n,2,15,3))
  for side in range(2):
   good = np.flatnonzero(hand['valid'][:,side])
   if len(good) < 2:
    raise ValueError('Insufficient valid HaMeR observations for the EP21 body fit')
   # Place the wrist on the room-camera ray through the same RGB pixel.
   obs = hand['joints_camera'][good,side].astype(float)
   wrist = obs[:,0]
   uv = wrist[:,:2]/wrist[:,2:] * np.diag(hand['K'])[:2] + hand['K'][:2,2]
   delta = (uv-[176,128])/154 * wrist[:,2:] - wrist[:,:2]
   obs[:,:,:2] += delta[:,None]
   query = np.clip(raw, good[0], good[-1])
   for joint in range(21):
    for axis in range(3):
     joints[:,side,joint,axis] = np.interp(query,good,obs[:,joint,axis])
   for joint,track in enumerate(hand['hand_pose_axis_angle'][good,side].transpose(1,0,2)):
    fingers[:,side,joint] = Slerp(good,R.from_rotvec(track))(query).as_rotvec()
  hands = dict(joints=joints,pose=fingers)
 print('Body and tray fit using temporal HaMeR:', args.hands,flush=True)
else:
 hands=np.load(wk/'mano.npz')
rel=hands['joints']@view[:,None].transpose(0,1,3,2);mid=rel[:,:,[0,9]].mean(2);ray=mid/-mid[:,:,2:];sep=np.linalg.norm(np.diff(ray[:,:,:2],axis=1)[:,0],axis=1)
center=sm(eye+ray.mean(1)*np.clip(.338/sep,.30,.77)[:,None],1.25)
layout=json.loads((wk.parent/'layout.json').read_text());home=np.c_[np.array(layout['trays']),[.683]*3];stack=np.array([-.012,-.535,.683]);rack=np.r_[layout['rack'][:2],.665]
trays=np.repeat(home[None],n,axis=0)
def trip(src,dst,t0,t1,ramp=8):
 part=(raw>=t0)&(raw<=t1);ii=np.where(part)[0];c=center[ii].copy();c[:,2]-=.025
 c[:,2]=np.maximum(c[:,2],np.linspace(src[2],dst[2],len(c))+.045*np.sin(np.linspace(0,np.pi,len(c))))
 # Approach the registered support surfaces continuously.
 l=smoothstep((raw[ii]-t0)/ramp)[:,None];r=smoothstep((t1-raw[ii])/ramp)[:,None]
 c=src+(c-src)*l;c=dst+(c-dst)*r
 return ii,c
for side,(a,b,rad) in enumerate([(3,183,19),(207,267,14),(328,389,20)]):
 dst=stack+[0,0,.014*side];ii,c=trip(home[side],dst,a,b,rad)
 trays[ii,side]=c;trays[raw>b,side]=dst
ii,c=trip(stack,rack,404,558,27)
for s in range(3):
 trays[ii,s]=c+[0,0,s*.014];trays[raw>558,s]=rack+[0,0,s*.014]
# Bind palms at the opposing rim contacts, and follow observed rays while changing grasps.
plane=np.interp(raw,[0,183,205,266,326,389,405,551,565,636],[.721,.72,.719,.74,.721,.75,.748,.74,.73,.709]);palm=eye[:,None]+ray*(eye[:,2]-plane)[:,None,None]
axis=unit(sm(ray[:,1,:2]-ray[:,0,:2],1.3));sidevec=np.c_[axis,np.zeros(n)]
for s,a,b,pre,post in [(0,0,182,1,12),(1,203,278,12,14),(2,323,392,15,8),(2,403,555,12,14)]:
 w=(smoothstep((raw-a+pre)/pre)*smoothstep((b+post-raw)/post))[:,None,None]
 rr=trays[:,s,None]+np.array([-1,1])[None,:,None]*sidevec[:,None]*.165+[0,0,.027]
 palm=palm*(1-w)+rr*w
palm=sm(palm,.65);right=unit(sm(view[:,:2,0],3));front=np.stack([-right[:,1],right[:,0]],1)
# The torso stays behind the head-mounted camera while leaning over the tables.
pel=sm(eye[:,:2]-.31*front,2)
for tab in home[:1].tolist()+[[0,0,0]]:
 centerxy=np.array(layout['tables'][0][1]) if tab[0]<-1 else np.zeros(2)
 edge=centerxy[1]-.59
 dx=np.abs(pel[:,0]-centerxy[0]);infront=smoothstep((1.0-dx)/.23)
 pel[:,1]-=np.maximum(pel[:,1]-(edge-.14),0)*infront
base=np.zeros((n,3,3));base[:,:2,0]=-right;base[:,2,1]=1;base[:,:2,2]=front
md=get_smpl().cuda();parents=md.parents.tolist()
# Combine overlapping stage-4 SMPL-X local rotations in their tangent representation.
prior=np.zeros((n,21,3));mass=np.zeros(n);betas=[]
prior_root = Path(os.environ.get('EP21_PRIOR_ROOT',repo/'outputs/ring'))
for start in [0,67,133]:
 p=torch.load(prior_root/f'ep21_{start:03d}/egomo3r/4_smpl_params.pth',map_location='cpu',weights_only=True)
 v=R.from_matrix(p['body_pose'].numpy().reshape(-1,3,3)).as_rotvec().reshape(80,21,3)
 w=np.minimum(np.minimum(np.arange(80)+1,np.arange(80,0,-1)),14);prior[start:start+80]+=v*w[:,None,None];mass[start:start+80]+=w;betas.append(p['betas'].numpy())
prior=sm(prior/mass[:,None,None],1.)
beta=ts(np.tile(np.median(np.concatenate(betas),0),(n,1)))
with torch.no_grad():rest=md(betas=beta).joints[:,:55]
r0=rest.detach().cpu().numpy()
ori=[]
for s in (0,1):
 k=25+s*15;w=20+s
 anat=basis(r0[:,k+3]-r0[:,w],r0[:,k]-r0[:,k+6]);obs=rel[:,s]
 ori.append(basis(obs[:,9]-obs[:,0],obs[:,5]-obs[:,17])@anat.transpose(0,2,1))
ori=ts(np.stack(ori,1));target=ts(palm)
# Alternating planted steps follow the room trajectory, including turning in place.
yaw=np.unwrap(np.arctan2(right[:,1],right[:,0]));walk=sm(pel,4); heading=sm(yaw,4)
dist=np.r_[0,np.cumsum(np.linalg.norm(np.diff(walk,axis=0),axis=1)+.21*np.abs(np.diff(heading)))]
feet=np.zeros((n,2,3));footyaw=np.zeros((n,2))
for s in (0,1):
 old=walk[0]+(s*2-1)*right[0]*.107;oldyaw=yaw[0];feet[:,s,:2]=old;footyaw[:,s]=oldyaw
 for x in np.arange(.04+s*.30,dist[-1],.60):
  start=np.searchsorted(dist,x);end=np.searchsorted(dist,x+.285);end=min(end,n-1)
  if end<=start:continue
  dest=min(np.searchsorted(dist,x+.44),n-1);pt=walk[dest]+(s*2-1)*right[dest]*.107
  u=np.clip((dist[start:end+1]-dist[start])/max(.001,dist[end]-dist[start]),0,1);w=smoothstep(u)
  feet[start:end+1,s,:2]=old+(pt-old)*w[:,None];feet[start:end+1,s,2]=.065*np.sin(np.pi*u)
  footyaw[start:end+1,s]=oldyaw+(yaw[dest]-oldyaw)*w
  feet[end:,s,:2]=pt;footyaw[end:,s]=yaw[dest];old=pt;oldyaw=yaw[dest]
feet[:,:,2]+=.085
# Match rest ankle heights to the actual neutral sole.
neutral=base[0:1];rn=md(betas=beta[:1]).vertices.detach().cpu().numpy()[0]
feet[:,:,2]+=float((r0[0,7,1]-rn[:,1].min())-.086)
fr=np.repeat(base[:,None],2,axis=1)
for s in (0,1):
 co=np.cos(footyaw[:,s]);si=np.sin(footyaw[:,s]);fr[:,s,:2,0]=np.stack([-co,-si],1);fr[:,s,:2,2]=np.stack([-si,co],1)
# Preserve moderate prior articulation and fit world contacts for arms and legs.
scale=np.full(21,.35);scale[[0,1,3,4,6,7,9,10]]=.15;scale[[2,5,8]]=.2
v0=sm(prior*scale[None,:,None],.75)
# Initialise downward arms and flexed elbows to break the straight-arm ambiguity.
v0[:,15,2]=-.85;v0[:,16,2]=.85;v0[:,17,1]=-.75;v0[:,18,1]=.75
v0[:,3,0]=.28;v0[:,4,0]=.28;v0[:,2,0]=.22;v0[:,5,0]=.23;v0[:,8,0]=.18
v0[:,11,0]=.13;v0[:,14,0]=.19
angles=ts(v0).requires_grad_()
leg=(r0[:,0,1]-r0[:,7,1]);height=leg+.086-.070+.25*(sm(eye[:,2],3)-1.25)
rootpos=ts(np.c_[pel,height]).requires_grad_();rootref=rootpos.detach().clone()
rootrot=ts(base);tfeet=ts(feet);ftrot=ts(fr);initial=ts(v0);restoff=rest[:,[28,43]]-rest[:,20:22]
elbowxy=palm[:,:,:2]*.4+pel[:,None,:]*.6+np.array([-1,1])[None,:,None]*right[:,None]*.195
def forward():
 local=axis_angle_to_matrix(angles);P=[rootpos];G=[rootrot]
 for j in range(1,22):
  par=parents[j];P.append(P[par]+(G[par]@(rest[:,j]-rest[:,par]).unsqueeze(-1)).squeeze(-1));G.append(G[par]@local[:,j-1])
 pos=torch.stack(P,1);rot=torch.stack(G,1);palm=pos[:,20:22]+(rot[:,20:22]@(restoff*.5).unsqueeze(-1)).squeeze(-1)
 return pos,rot,palm,local
opt=torch.optim.Adam([angles,rootpos],lr=.029)
fore=ts(front);rt=ts(right);et=ts(elbowxy)
headheight=ts(1.40+.56*(sm(eye[:,2],3)-1.20));headxy=ts(eye[:,:2]-.045*front)
for step in range(440):
 pos,rot,pr,local=forward()
 ankle=pos[:,[7,8]];footrot=rot[:,[10,11]]
 knees=pos[:,[4,5],:2]-(pos[:,[1,2],:2]+ankle[:,:,:2])*.5
 loss=20*(pr-target).square().mean()+15*(ankle-tfeet).square().mean()+.25*(footrot-ftrot).square().mean()+.12*(rot[:,20:22]-ori).square().mean()+2.2*(rootpos-rootref).square().mean()+.8*(pos[:,18:20,:2]-et).square().mean()+.015*(angles-initial).square().mean()+.028*angles.diff(dim=0).square().mean()+.45*(knees*rt[:,None]).sum(-1).square().mean()+1.2*torch.relu(.045-(knees*fore[:,None]).sum(-1)).square().mean()
 loss+=2.2*(pos[:,15,2]-headheight).square().mean()+.9*(pos[:,15,:2]-headxy).square().mean()+.95*(rot[:,[7,8]]-ftrot).square().mean()
 loss+=.07*(angles[:,[2,5,8,11,14]]-initial[:,[2,5,8,11,14]]).square().mean()
 opt.zero_grad();loss.backward();opt.step()
with torch.no_grad():
 pos,rot,pr,local=forward()
 p=dict(betas=beta,global_orient=rootrot,body_pose=local,transl=rootpos-rest[:,0])
 for s,key in enumerate(('left_hand_pose','right_hand_pose')):p[key]=axis_angle_to_matrix(ts(sm(hands['pose'][:,s],.85)))
 res=md(**p);vertices=res.vertices.cpu().numpy();j=res.joints.cpu().numpy()
 assert np.isfinite(vertices).all()
 np.savez_compressed(out/'motion.npz',vertices=vertices,faces=md.faces.astype('i4'),joints=j,trays=trays.astype('f'),fps=np.array(10.),source_indices=raw,camera_xyz=eye.astype('f'),camera_rotation=view.astype('f'),palm_target=palm.astype('f'))
 torch.save({k:v.cpu() for k,v in p.items()},out/'smplx_room.pth')
 print('palm error cm',np.percentile((pr-target).norm(dim=-1).cpu()*100,[50,95,100]),'floor range',np.percentile(vertices[:,:,2].min(1),[0,50,100]),'head z',np.percentile(j[:,15,2],[0,50,100]))
