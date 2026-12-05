import numpy as np,cv2,json
from scipy.optimize import least_squares
from pathlib import Path
wk=Path(__file__).resolve().parent
# Coordinates are in the original 352 x 256 frames, following the tabletop perimeter.
records={122:([(39,59),(102,42),(188,75),(143,112)],[(123,85,21,11),(154,70,18,9)]),
135:([(54,53),(123,42),(211,96),(147,138)],[(134,98,24,15),(171,85,20,12)]),
145:([(65,57),(138,49),(228,114),None],[(140,114,27,18),(183,99,22,14)]),
160:([(85,41),(168,34),(257,150),None],[(139,127,33,26),(201,113,29,23)])}
data=[]
for n,(corn,ells) in records.items():
 im=cv2.imread(str(wk/'frames'/f'v{n:03}.jpg'));lab=cv2.cvtColor(im,cv2.COLOR_BGR2LAB).astype(float)
 circles=[]
 for x,y,rx,ry in ells:
  edges=[]
  for t in np.arange(40)*2*np.pi/40:
   u=np.array([np.cos(t)*rx,np.sin(t)*ry]);r=np.arange(.69,1.32,.02)
   uv=np.rint([x,y]+r[:,None]*u).astype(int);lum=lab[uv[:,1],uv[:,0],0];delta=lum[3:]-lum[:-3]
   j=delta.argmax()
   if delta[j]>13:edges.append([x,y]+(r[j]+.03)*u)
  circles.append(np.array(edges))
 data.append((corn,circles))
def plane(w,l):return np.float32([[-w/2,l/2],[w/2,l/2],[w/2,-l/2],[-w/2,-l/2]])
start=[.70,1.18,-.16,-.26,.16,-.20]
for corn,_ in data:
 q=corn.copy();q[-1]=q[-1] or (q[0][0]+q[2][0]-q[1][0],q[0][1]+q[2][1]-q[1][1])
 h=cv2.getPerspectiveTransform(plane(*start[:2]),np.float32(q));start.extend(h.ravel()[:8])
def err(v):
 w,l=v[:2];centers=v[2:6].reshape(2,2);e=[]
 for j,(corn,circles) in enumerate(data):
  h=np.r_[v[6+j*8:14+j*8],1].reshape(3,3)
  for p,q in zip(plane(w,l),corn):
   if q is not None:
    pt=h@[*p,1];e.extend((pt[:2]/pt[2]-q)/1.3)
  inv=np.linalg.inv(h)
  for c,xy in zip(centers,circles):
   pp=np.c_[xy,np.ones(len(xy))]@inv.T
   e.extend((np.linalg.norm(pp[:,:2]/pp[:,2:]-c,axis=1)-.16)*80)
 return e
v=least_squares(err,start,loss='soft_l1',x_scale='jac',diff_step=1e-4,max_nfev=300).x
print(v[:6]);(wk/'plan.json').write_text(json.dumps(v[:6].tolist()))
