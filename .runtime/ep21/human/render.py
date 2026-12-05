from pathlib import Path
import sys,subprocess
import numpy as np,mujoco as mj
from PIL import Image
from scene_output import output_directory

wk = Path(__file__).resolve().parent
out = output_directory(sys.argv[1:])
sys.path.insert(0,str(out))
from replay import Episode
ep=Episode(out);m,d=ep.model,ep.data
preview='--preview' in sys.argv
width,height=(640,360) if preview or '--height' in sys.argv or '--posture' in sys.argv or '--joint' in sys.argv or '--anatomy' in sys.argv else (1024,576)
r=mj.Renderer(m,height,width)
cam=mj.MjvCamera();ep.camera(cam)
def smooth(x):x=np.clip(x,0,1);return x*x*(3-2*x)
def framing(raw):
 index=np.clip(raw*ep.rate/30,0,len(ep.pelvis)-1);i=int(index);j=min(i+1,len(ep.pelvis)-1);u=index-i
 focus=(1-u)*ep.pelvis[i,:2]+u*ep.pelvis[j,:2]
 az=125+53*smooth((raw-25)/45)-53*smooth((raw-122)/40)+55*smooth((raw-411)/65)
 cam.azimuth=az;cam.elevation=-19-5*smooth((raw-120)/50)+5*smooth((raw-470)/50)
 cam.distance=2.96+.36*smooth((raw-25)/40)-.36*smooth((raw-140)/40)
 cam.lookat[:]=[*focus,.81]
detail='--hands' in sys.argv
if detail:
 from scipy.ndimage import gaussian_filter1d
 with np.load(out/'motion.npz') as seq:
  joints=seq['joints']
  center=gaussian_filter1d(joints[:,[20,21,28,43]].mean(1),2,axis=0)
  direction=center[:,:2]-joints[:,0,:2]
  azimuth=np.rad2deg(gaussian_filter1d(np.unwrap(np.arctan2(-direction[:,1],-direction[:,0])),5))
  span=np.linalg.norm(joints[:,21]-joints[:,20],axis=1)
  distance=gaussian_filter1d(np.maximum(.72,.45+span),4)
def render(raw,angle=None):
 ep.set_time(raw/30);mj.mjr_uploadMesh(m,r._mjr_context,ep.mesh_id)
 framing(raw)
 if detail:
  i=min(round(raw*ep.rate/30),len(center)-1)
  cam.lookat[:]=center[i];cam.azimuth=azimuth[i]+75*smooth((raw-485)/40);cam.elevation=-50-5*smooth((raw-485)/40);cam.distance=distance[i]
 if angle is not None:cam.azimuth=angle
 r.update_scene(d,camera=cam);return r.render()
if preview:
 rows=[]
 for raw in [0,112,240,480,550,628]:
  rows.append(np.hstack([render(raw,a) for a in (None,180,220,20)]))
 Image.fromarray(np.vstack(rows)).resize((1408,1188)).save(str(wk/'views.jpg'))
else:
 stem='ep21_scene_hands' if detail else 'ep21_scene_body'
 temp_video=out/(stem+'_rendering.mp4')
 with subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{width}x{height}','-r','30','-i','-','-c:v','libx264','-threads','5','-preset','fast','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(temp_video)],stdin=subprocess.PIPE) as proc:
  for raw in range(638):proc.stdin.write(render(raw).tobytes())
  proc.stdin.close();assert proc.wait()==0
 temp_video.replace(out/(stem+'.mp4'))
r.close()
