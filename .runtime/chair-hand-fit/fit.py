from pathlib import Path
import numpy as np,torch,smplx,json
from smplx.vertex_ids import vertex_ids
from smplx.lbs import batch_rodrigues,batch_rigid_transform
from scipy.ndimage import median_filter
torch.set_num_threads(4)
w=Path('.runtime/chair-hand-fit');c='office-chair-push-mocap-walk'
out=Path('outputs')/(c+'-flowhmr');d=dict(np.load(out/'smplx_camera_24fps.npz'))
source=np.load(w/'scene.npz'); crop=np.load(w/'crop_points.npy');K=d['camera_K'];ks=source['K']
as_t=lambda x:torch.as_tensor(x,dtype=torch.float32,device='cuda')
# Keep the FlowHMR camera intrinsics and pelvis untouched. Re-express the
# source scene through the same pixels and match depth at the fixed shoulders.
scale=np.median(d['joints'][:,[16,17],2]/source['torso'][:,1:,2])
M=np.linalg.inv(K)@ks*scale
target=source['joints']@M.T; anchor=source['chair_anchors']@M.T
def uvnp(x):return x[...,:2]/x[...,2:]*K[[0,1],[0,1]]+K[:2,2]
uvscene=uvnp(target);vis=source['visible']; gaps=source['source_gaps']
modelpath=Path('.runtime/motion_diffusion/data/smpl_data/smplx/SMPLX_NEUTRAL.npz')
m=smplx.SMPLX(str(modelpath),use_pca=False,flat_hand_mean=True,ext='npz').cuda()
base=as_t(np.concatenate([d[k].reshape(192,-1,3) for k in ['global_orient','body_pose','jaw_pose','leye_pose','reye_pose','left_hand_pose','right_hand_pose']],axis=1))
trans=as_t(d['transl']); ids=[16,17,18,19,20,21,*range(25,55)]
# FK and skinning only the vertices touched by the constraints.
shaped=m.v_template+torch.einsum('vdk,k->vd',m.shapedirs,as_t(d['betas'][0]))
rest=m.J_regressor@shaped
dom=m.lbs_weights.argmax(-1).cpu().numpy()
fgn=['thumb','index','middle','ring','pinky']
tvid=[];jointids=[];groups=[]
for si,side in enumerate(['l','r']):
 tvid.extend([vertex_ids['smplx'][side+f] for f in fgn])
 fk=[]; handgroups=[]
 for offs in [12,0,3,9,6]:
  chain=np.arange(3)+25+15*si+offs;fk.extend(chain)
  handgroups.append(np.where(np.isin(dom,chain))[0])
 wrist=20+si
 palm=np.where((dom==wrist)&(torch.linalg.norm(shaped-rest[wrist],dim=1).cpu().numpy()<.13))[0]
 groups+=handgroups+[palm];jointids.append(fk)
used=np.unique(np.concatenate([tvid,*groups])); 
gids=[np.searchsorted(used,g) for g in groups];tips=np.searchsorted(used,tvid)
pd=m.posedirs.reshape(486,-1,3)[:,used].reshape(486,-1).contiguous();bs=shaped[used]
weights=m.lbs_weights[used].contiguous()
N=len(base);eye=torch.eye(3,device='cuda');param=torch.nn.Parameter(torch.zeros((N,len(ids),3),device='cuda')); target3=as_t(target); t2=as_t(uvscene)
observed=as_t(np.nan_to_num(crop)); mask=as_t(np.isfinite(crop[...,0])*(.30+.70*vis[:,:,:21])*np.clip(1.4-np.linalg.norm(np.nan_to_num(crop)-uvscene[:,:,:21],axis=-1)/60,.1,1))
active=as_t(np.clip((.008-gaps)/.004,0,1)).reshape(N,12);anc=as_t(anchor.reshape(N,12,3))
def forward():
 pose=base.clone();pose[:,ids]+=param
 rot=batch_rodrigues(pose.reshape(-1,3)).view(N,55,3,3)
 joints,A=batch_rigid_transform(rot,rest.expand(N,-1,-1),m.parents)
 off=((rot[:,1:]-eye).reshape(N,486)@pd).reshape(N,-1,3)
 T=(weights@A.view(N,55,16)).view(N,-1,4,4)
 v=(T[:,:,:3,:3]@(bs+off).unsqueeze(-1)).squeeze(-1)+T[:,:,:3,3]+trans[:,None]
 j=joints+trans[:,None];p=[]
 for si in range(2):
  fing=j[:,jointids[si]].reshape(N,5,3,3)
  fim=torch.cat([fing,v[:,tips[si*5:si*5+5],None]],dim=2).reshape(N,20,3)
  p.append(torch.cat([j[:,20+si,None],fim,j[:,18+si,None],j[:,16+si,None]],dim=1))
 return pose,j,v,torch.stack(p,dim=1)
def measure(v,p):
 uv=p[...,:2]/p[...,2:]*as_t(K[[0,1],[0,1]])+as_t(K[:2,2])
 ds=torch.stack([((v[:,g]-anc[:,i,None])**2).sum(-1).min(-1).values for i,g in enumerate(gids)],dim=1)
 return uv,ds
def robust(x,a=1.):return (torch.sqrt(x*x+a*a)-a)
# Errors in units of 10 pixels and 1 cm. Invisible joints are also guided
# weakly by their source rig; confidently visible crop evidence has more weight.
wp=as_t(np.broadcast_to(np.array([1.4,*([.65,.85,1.,1.5]*5),1.2,0]),(N,2,23)).copy())
wp*=.60+as_t(vis)*.40
def metrics(v,p):
 uv,ds=measure(v,p)
 er=torch.linalg.norm(uv[:,:,:21]-t2[:,:,:21],dim=-1)
 obs=torch.linalg.norm(uv[:,:,:21]-observed,dim=-1)
 return {'visible_fingertips_px':float(er[:,:,4::4][as_t(vis[:,:,4:21:4]).bool()].median()),'wrist_px':float(er[:,:,0].median()),'crop_px':float(obs[mask>.5].median()),'contact_anchor_mm':float(ds[active>.75].sqrt().median()*1000),'left133_tip_px':er[133,0,4::4].tolist()}
opt=torch.optim.Adam([param],lr=.035)
for step in range(381):
 pose,j,v,p=forward();uv,ds=measure(v,p)
 if step==0: ini=metrics(v,p);print('before',ini,flush=True)
 # Full three-dimensional joint targets stabilize foreshortening and the
 # relative ordering of the fingers seen edge-on in the video.
 image=(robust((uv-t2)/10).mean(-1)*wp).mean()
 image_aux=(robust((uv[:,:,:21]-observed)/10).mean(-1)*mask).mean()
 spatial=(robust((p-target3)/.013).mean(-1)*wp).mean()
 con=(robust(ds.clamp_min(1e-12).sqrt()/.004)*active).sum()/active.sum()
 sm=robust(torch.diff(pose[:,ids],n=2,dim=0)/.040).mean()
 prior=(param[:,:6]**2).mean()*.2+(param[:,6:]**2).mean()*.06
 loss=image*2.0+image_aux*.65+spatial*1.2+con*(0 if step<65 else .55)+sm*.16+prior
 opt.zero_grad();loss.backward();opt.step()
 if step in [140,265,330]:
  for g in opt.param_groups:g['lr']*=.45
 if step%100==0:print(step,round(float(loss),3),flush=True)
with torch.no_grad():
 pose,j,v,p=forward();fin=metrics(v,p); print('after',fin,flush=True)
 data=d.copy();po=pose.cpu().numpy(); data.update(body_pose=po[:,1:22].reshape(N,63),left_hand_pose=po[:,25:40].reshape(N,45),right_hand_pose=po[:,40:55].reshape(N,45))
 verts=[];joints=[]
 keys=['global_orient','transl','body_pose','left_hand_pose','right_hand_pose','jaw_pose','leye_pose','reye_pose','expression','betas']
 for i in range(0,N,12):
  result=m(**{key:as_t(data[key][i:i+12]) for key in keys})
  assert torch.max(torch.abs(result.vertices[:,used]-v[i:i+12]))<1e-5
  verts.append(result.vertices.cpu().numpy());joints.append(result.joints[:,:55].cpu().numpy())
 data['joints']=np.concatenate(joints)
 assert np.array_equal(d['body_pose'].reshape(N,21,3)[:,:15],data['body_pose'].reshape(N,21,3)[:,:15])
 assert all(np.array_equal(d[k],data[k]) for k in ['transl','global_orient','betas'])
 assert np.max(np.abs(d['joints'][:,:18]-data['joints'][:,:18]))<1e-5
 data.pop('reference_keypoints_reprojection_median_px',None)
 data.update(hand_refinement='Bilateral crop landmarks, posed source rig and grip-surface anchors; root/torso/legs fixed',chair_source_camera_to_output=M)
 np.savez_compressed(out/'smplx_camera_hands_refined_24fps.npz',**data)
 np.save(w/'vertices.npy',np.concatenate(verts));np.save(w/'projected_hands.npy',measure(v,p)[0].cpu().numpy())
 (w/'metrics.json').write_text(json.dumps(dict(before=ini,after=fin),indent=2))
