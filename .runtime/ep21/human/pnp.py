import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from roomcams import WORK as wk, TABLE_ORIGIN, point_map, reconstruction_transforms, room_cameras
import cv2
from scipy.ndimage import gaussian_filter1d
parser = argparse.ArgumentParser(description="Refine EP21 room camera poses at 10 Hz")
parser.add_argument('--output-dir', type=Path, default=wk/'human')
work = parser.parse_args().output_dir
work.mkdir(parents=True, exist_ok=True)
transforms = reconstruction_transforms(wk)
anchors = room_cameras(wk, transforms)
frames, positions, orient = (anchors[k] for k in ('frames','positions','orient'))
cv2.setNumThreads(2)
cap=cv2.VideoCapture(str(next((wk.parents[1]/'raw-data/Open-HumanWAM-50K/clips').glob('02-ep21*'))))
gray=[]
while True:
 ok,img=cap.read()
 if not ok:break
 gray.append(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY))
cap.release()
if len(gray) != 638:
 raise ValueError(f'EP21 requires 638 frames, decoded {len(gray)}')
paths={k:[] for k in range(0,638,3)}
for ii,a in enumerate(frames):
 folder='startsfm' if a<=88 else 'sfm'
 S,T=transforms[folder]
 cloud=point_map(wk,folder,a)@S.T+T+TABLE_ORIGIN
 h,w=cloud.shape[:2]
 mask=np.full((256,352),255,'u1');mask[155:,35:310]=0;mask[189:]=0
 k=cv2.goodFeaturesToTrack(gray[a],450,.003,5,mask=mask).reshape(-1,2)
 uv=np.rint((k-[176,128])*w/352+[w/2,h/2]).astype(int);valid=(uv[:,1]>1)&(uv[:,1]<h-1)&(uv[:,0]>1)&(uv[:,0]<w-1)
 k=k[valid];uv=uv[valid];world=cloud[uv[:,1],uv[:,0]]
 for sign in [-1,1]:
  good=np.isfinite(world).all(1);pts=k.copy();prev=a
  end=frames[ii+sign] if 0<=ii+sign<len(frames) else (0 if sign<0 else 637)
  for now in sorted([k for k in paths if (k-a)*sign>=0 and (end-k)*sign>=0],reverse=sign<0):
   if prev!=now:
    p1,st,e=cv2.calcOpticalFlowPyrLK(gray[prev],gray[now],pts,None,winSize=(19,19),maxLevel=3)
    p0,ss,_=cv2.calcOpticalFlowPyrLK(gray[now],gray[prev],p1,None,winSize=(19,19),maxLevel=3)
    good&=(st.ravel()>0)&(ss.ravel()>0)&(np.linalg.norm(p0-pts,axis=1)<1.6)&(e.ravel()<24)
    pts=p1;prev=now
   if good.sum()>=10:paths[now].append((world[good],pts[good]))
pos=positions.copy();rot=orient.copy();accepted=np.zeros(213,bool)
K=np.array([[154.,0,176],[0,154,128],[0,0,1]])
for raw,obs in paths.items():
 i=raw//3
 if not obs:continue
 P,Q=map(np.concatenate,zip(*obs));ok,rr,tt,ii=cv2.solvePnPRansac(P,Q,K,None,iterationsCount=150,reprojectionError=3.,flags=cv2.SOLVEPNP_EPNP)
 if not ok or len(ii)<12:continue
 rr,tt=cv2.solvePnPRefineLM(P[ii[:,0]],Q[ii[:,0]],K,None,rr,tt)
 r=cv2.Rodrigues(rr)[0].T;o=-r@tt[:,0]
 if np.linalg.norm(o-pos[i])>.32 or Rotation.from_matrix(r.T@rot[i]).magnitude()>.9:continue
 pos[i]=o;rot[i]=r;accepted[i]=1
print('PnP frames',accepted.sum(),flush=True)
def filtered(x):return gaussian_filter1d(x,1.1,axis=0,mode='nearest')
pos=positions+filtered(np.clip(pos-positions,-.20,.20))
rot=orient@Rotation.from_rotvec(filtered(Rotation.from_matrix(orient.transpose(0,2,1)@rot).as_rotvec())).as_matrix()
np.savez(work/'sfm_room.npz',**anchors)
np.savez(work/'trackedcam.npz',pos=pos,rot=rot,accepted=accepted)
