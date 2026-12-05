import json,cv2,numpy as np
from pathlib import Path
from scene_alignment import similarity, point_map
wk=Path(__file__).resolve().parent
W,L,*_=json.loads((wk/'plan.json').read_text())
def sample(n,uv):
 if n not in maps:
  maps[n]=point_map(wk,'sfm',n)
 arr=maps[n];h,w=arr.shape[:2];x,y=np.rint((np.array(uv)-[176,128])*w/352+[w/2,h/2]).astype(int);return np.median(arr[max(0,y-2):y+3,max(0,x-2):x+3],axis=(0,1))
maps={};ref=np.array([[54,53],[123,42],[211,96],[147,138]],float)
# Fit a similarity on interior tabletop samples from two distinct views, clear of hands.
ps=[];qs=[]
for n,quad in [(135,ref),(122,[[39,59],[102,42],[188,75],[143,112]])]:
 H=cv2.getPerspectiveTransform(np.float32([[-W/2,L/2],[W/2,L/2],[W/2,-L/2],[-W/2,-L/2]]),np.float32(quad))
 for x in np.linspace(-.43*W,.43*W,6):
  for y in np.linspace(-.43*L,.43*L,9):
   q=H@[x,y,1];ps.append(sample(n,q[:2]/q[2]));qs.append([x,y,0])
p=np.array(ps);q=np.array(qs)
A,b=similarity(p,q)
for _ in range(4):
 err=np.linalg.norm(p@A.T+b-q,axis=1);sel=err<np.quantile(err,.8);A,b=similarity(p[sel],q[sel])
def pts(n,uvs):return np.array([sample(n,uv)@A.T+b for uv in uvs])
print('desk ref errors',np.quantile(np.linalg.norm(p@A.T+b-q,axis=1),[.5,.9]))
results={}
for n,region in [(0,[(75,14),(179,14),(278,187),(103,242),(176,146)]),(135,ref),(480,[(220,64),(267,79),(264,97),(213,80),(236,135),(172,119),(56,202)]),(510,[(149,90),(211,97),(214,128),(140,116),(239,192),(300,205)]),(600,[(129,88),(231,97),(229,152),(118,144),(250,210)]),(122,[(145,138),(132,144),(294,195),(274,227)]),(75,[(181,62),(281,61),(176,92),(210,82)])]:
 r=pts(n,region);results[n]=r.tolist();print(n,np.round(r,2))
(wk/'registration.json').write_text(json.dumps(dict(points=results,A=A.tolist(),b=b.tolist())))
