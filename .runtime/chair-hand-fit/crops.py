import os
from pathlib import Path
import cv2,numpy as np, mediapipe as mp
from mediapipe.tasks.python import vision,BaseOptions
w=Path('.runtime/chair-hand-fit'); d=np.load(w/'scene.npz');k=d['K'];p=d['joints'][:,:,:21];uv=p[...,:2]/p[...,2:]*k[[0,1],[0,1]]+k[:2,2]
cap=cv2.VideoCapture(os.environ.get('CHAIR_PUSH_VIDEO', str(Path.cwd().parent / 'mesh_reconstruction/mesh-creat/outputs/office-chair/office-chair-push-mocap-walk.mp4')))
params=vision.HandLandmarkerOptions(base_options=BaseOptions(model_asset_path='.runtime/handstudy/hand_landmarker.task'),num_hands=2,min_hand_detection_confidence=.22,min_hand_presence_confidence=.32)
net=vision.HandLandmarker.create_from_options(params);refs=np.full_like(uv,np.nan)
for i in range(192):
 ok,im=cap.read();assert ok
 for s,u in enumerate(uv[i]):
  mid=(u.min(0)+u.max(0))*.5; span=max(np.ptp(u,axis=0))*2.45; side=256;scale=side/span
  affine=np.c_[np.eye(2)*scale,side/2-scale*mid]
  crop=cv2.warpAffine(im,affine,(side,side))
  if i==133:cv2.imwrite(str(w/f'crop{s}.jpg'),crop)
  det=net.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(crop,cv2.COLOR_BGR2RGB))).hand_landmarks
  cand=[(np.array([(a.x,a.y) for a in h])-.5)*span+mid for h in det]
  if cand:
   q=min(cand,key=lambda r:np.median(np.linalg.norm(r-u,axis=-1)))
   if np.median(np.linalg.norm(q-u,axis=-1))<span*.20:refs[i,s]=q
np.save(w/'crop_points.npy',refs)
print('hands observed',np.isfinite(refs[:,:,0,0]).sum(0))
