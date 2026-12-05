import os
from pathlib import Path
import numpy as np, torch, cv2,subprocess
from pytorch3d.structures import Meshes
from pytorch3d.renderer.mesh.rasterize_meshes import rasterize_meshes
w=Path('.runtime/chair-hand-fit');name='office-chair-push-mocap-walk';out=Path('outputs')/(name+'-flowhmr')
a=np.load(w/'vertices_before.npy',mmap_mode='r');b=np.load(w/'vertices.npy',mmap_mode='r')
data=np.load(out/'smplx_camera_hands_refined_24fps.npz'); K=data['camera_K']; M=data['chair_source_camera_to_output']
f=lambda x:torch.tensor(x,device='cuda',dtype=torch.float32)
faces=torch.tensor(np.load('.runtime/motion_diffusion/data/smpl_data/smplx/SMPLX_NEUTRAL.npz')['f'].astype('int64'),device='cuda')
ch=np.load(w/'chair_geo.npz');cmat=ch['mats'];cv=ch['verts'];cf=torch.tensor(ch['faces'].astype('int64'),device='cuda')
allf=torch.cat([faces,cf+10475])
ref=np.load(w/'scene.npz');r=ref['joints'][:,:,:21];kr=ref['K'];uv=r[...,:2]/r[...,2:]*kr[[0,1],[0,1]]+kr[:2,2];light=f([-.4,-.55,-.73]);light/=torch.linalg.norm(light)
cap=cv2.VideoCapture(os.environ.get('CHAIR_PUSH_VIDEO', str(Path.cwd().parent / 'mesh_reconstruction/mesh-creat/outputs/office-chair/office-chair-push-mocap-walk.mp4')));cv2.setNumThreads(1)
def writer(dest,W,H):
 return subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{H}','-r','24','-i','-','-c:v','libx264','-threads','4','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(out/dest)],stdin=subprocess.PIPE)
def mesh(v,chair):
 q=f(v);mf=Meshes(verts=[q],faces=[faces]);norm=mf.verts_normals_packed()
 q=torch.cat([q,f(chair)])
 pix=q[:,:2]/q[:,2:]*f(K[[0,1],[0,1]])+f(K[:2,2])
 return q,pix,norm
def render(info,im,base,ratio):
 q,px,norm=info;H,W=im.shape[:2]
 p=torch.cat([(f([W,H])*.5-(px-f(base))*ratio)/(H/2),q[:,2:]],dim=-1)
 m=Meshes(verts=[p],faces=[allf]);idx,z,b,_=rasterize_meshes(m,image_size=(H,W),faces_per_pixel=1,max_faces_per_bin=40000,bin_size=64 if W>384 else 32,perspective_correct=True)
 ix=idx[0,:,:,0];hit=(ix>=0)&(ix<len(faces))
 if not hit.any():return im
 ns=(norm[faces[ix[hit]]]*b[0,:,:,0][hit][:,:,None]).sum(1)
 lum=.58+.42*(torch.nn.functional.normalize(ns,dim=-1)@light).clamp_min(0)
 img=im.copy();mask=hit.cpu().numpy();img[mask]=(.20*img[mask]+.80*lum.cpu().numpy()[:,None]*[170,233,98]).astype('uint8');return img
def label(im,txt):
 cv2.putText(im,txt,(11,23),cv2.FONT_HERSHEY_SIMPLEX,.55,(22,30,29),3,cv2.LINE_AA)
 cv2.putText(im,txt,(11,23),cv2.FONT_HERSHEY_SIMPLEX,.55,(252,252,250),1,cv2.LINE_AA)
 return im
p1=writer('hand_refinement_comparison.mp4',1152,576);p2=writer('smplx_hands_refined_overlay.mp4',1920,540)
for i in range(192):
 ok,im=cap.read();assert ok
 chair=(cv@cmat[i,:3,:3].T+cmat[i,:3,3])@M.T
 bef=mesh(a[i],chair);aft=mesh(b[i],chair)
 mini=cv2.resize(im,(960,540),interpolation=cv2.INTER_AREA)
 p2.stdin.write(np.hstack([mini,render(aft,mini,[0,0],.25)]).tobytes())
 rows=[]
 for s in range(2):
  pts=uv[i,s];mid=(pts.min(0)+pts.max(0))*.5
  H=288;W=384;span=max(pts.ptp(0).max()*1.75,150.);scale=H/span;base=mid-[W/(2*scale),H/(2*scale)]
  affine=np.c_[np.eye(2)*scale,-base*scale];crop=cv2.warpAffine(im,affine,(W,H))
  side=['Left hand','Right hand'][s]
  rows.append(np.hstack([label(crop.copy(),side+' | Original'),label(render(bef,crop,base,scale),'Before'),label(render(aft,crop,base,scale),'Refined')]))
 frame=np.vstack(rows);p1.stdin.write(frame.tobytes())
 if i==133:cv2.imwrite(str(out/'hand_comparison_5_54s.jpg'),frame,[cv2.IMWRITE_JPEG_QUALITY,95])
for p in (p1,p2):p.stdin.close();assert p.wait()==0
