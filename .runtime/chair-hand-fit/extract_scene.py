import bpy, numpy as np, os
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from bpy_extras.object_utils import world_to_camera_view
from pathlib import Path
save=Path(os.environ['HAND_WORK']); sc=bpy.context.scene;rig=bpy.data.objects['Armature'];skin=bpy.data.objects['renderpeople_nathan_Surface'];chair=bpy.data.objects['upper'];cam=sc.camera
sc.frame_set(1); dg=bpy.context.evaluated_depsgraph_get()
ch=chair.evaluated_get(dg); mesh=ch.data
bvh=BVHTree.FromPolygons([v.co for v in mesh.vertices],[p.vertices[:] for p in mesh.polygons])
# Select hand vertices by dominant skin weight; tag each finger individually.
names=[g.name for g in skin.vertex_groups]
fingers=['Thumb','Index','Middle','Ring','Pinky'];sides=['Left','Right']
groups=[[[] for _ in range(6)] for s in sides]
for v in skin.data.vertices:
 if not v.groups:continue
 g=names[max(v.groups,key=lambda a:a.weight).group]
 for si,s in enumerate(sides):
  if s+'Hand' in g:
   fi=next((n for n,f in enumerate(fingers) if f in g),5)
   groups[si][fi].append(v.index)
print('groups',[[len(a) for a in g] for g in groups],flush=True)
cvmat=np.diag([1.,-1.,-1.,1.])@np.array(cam.matrix_world.inverted())
def cv(world):return (cvmat@np.append(world,1))[:3]
def transform(x,m):return x@np.asarray(m)[:3,:3].T+np.asarray(m)[:3,3]
def arr(obj):
 x=np.empty(len(obj.vertices)*3,np.float32);obj.vertices.foreach_get('co',x);return x.reshape(-1,3)
# In this rig the edit-bone tail is a control handle; take distal skin vertices for the visible fingertip.
tips=[[] for _ in sides]
for si,sd in enumerate(sides):
 for f,group in zip(fingers,groups[si]):
  tips[si].append(np.array([g for g in group if names[max(skin.data.vertices[g].groups,key=lambda a:a.weight).group].endswith(f+'3')],dtype=int))
p_m=cam.calc_matrix_camera(dg,x=3840,y=2160)
K=np.array([[1920*p_m[0][0],0,1920*(1-p_m[0][2])],[0,1080*p_m[1][1],1080*(1+p_m[1][2])],[0,0,1.]])
joints=[];vis=[];anchors=[];dist=[];torsos=[];segs=[]
# Separate surface anchors for the palmar and distal portions of each finger.
for fi in range(1,193):
 sc.frame_set(fi); dg=bpy.context.evaluated_depsgraph_get()
 se=skin.evaluated_get(dg); ch=chair.evaluated_get(dg)
 T=ch.matrix_world;inv=T.inverted()
 sv=arr(se.data);local=transform(sv,inv@se.matrix_world)
 rigmat=rig.matrix_world
 def bone(n,tail=False):
  b=rig.pose.bones['rig:'+n];return rigmat@(b.tail if tail else b.head)
 torso=[bone('Hips'),bone('LeftArm'),bone('RightArm')]
 torsos.append([cv(p) for p in torso])
 jf=[];vf=[];af=[];df=[]
 for si,s in enumerate(sides):
  pp=[bone(s+'Hand')]
  for f in fingers:
   for ix in range(1,4):pp.append(bone(s+'Hand'+f+str(ix)))
   idx=tips[si][fingers.index(f)]
   endpts=transform(sv[idx],se.matrix_world)
   seg=np.array(pp[-1])-np.array(pp[-2])
   # For curled fingers the last segment can turn substantially from the previous one.
   # The distal skin cluster is farthest from the last knuckle.
   dist_tip=np.linalg.norm(endpts-np.array(pp[-1]),axis=1)
   pp.append(Vector(endpts[np.argsort(dist_tip)[-4:]].mean(0)))
  pp.extend([bone(s+'ForeArm'),bone(s+'Arm')])
  jf.append([cv(p) for p in pp]); vv=[]
  for p in pp:
   ray=p-cam.matrix_world.translation
   ok,hit,*_=sc.ray_cast(dg,cam.matrix_world.translation,ray.normalized(),distance=ray.length)
   vv.append(not ok or (hit-p).length<(.025 if len(vv) in (0,21,22) else .014))
  vf.append(vv);aa=[];dd=[]
  for grp in groups[si]:
   near=[bvh.find_nearest(Vector(local[g])) for g in grp]
   pos,normal,index,ds=min(near,key=lambda a:a[-1])
   aa.append(cv(T@pos));dd.append(ds*T.to_scale().x)
  af.append(aa);df.append(dd)
 joints.append(jf);vis.append(vf);anchors.append(af);dist.append(df)
np.savez(save/'scene.npz',joints=joints,visible=vis,chair_anchors=anchors,source_gaps=dist,torso=torsos,K=K)
print('K',K,'gap mm',np.round(np.array(dist)[133]*1000,1),flush=True)
