"""Play EP21 with MuJoCo. Install mujoco>=3.3, scipy, numpy and run python replay.py."""
from pathlib import Path
import time
import numpy as np
import mujoco
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

class Episode:
    def __init__(self, directory=None):
        base=Path(directory or Path(__file__).parent)
        self.model=m=mujoco.MjModel.from_xml_path(str(base/'mujoco/scene_human.xml'))
        self.data=d=mujoco.MjData(m)
        with np.load(base/'motion.npz') as a:
            self.vertices=a['vertices']
            self.pelvis=a['joints'][:,0]
            self.trays=a['trays']
            self.rate=float(a['fps'])
        self.mesh_id=mid=m.mesh('episode_person_mesh').id
        self.body_id=m.body('episode_person').mocapid[0]
        self.sl=slice(m.mesh_vertadr[mid],m.mesh_vertadr[mid]+m.mesh_vertnum[mid])
        self.nl=slice(m.mesh_normaladr[mid],m.mesh_normaladr[mid]+m.mesh_normalnum[mid])
        fs=slice(m.mesh_faceadr[mid],m.mesh_faceadr[mid]+m.mesh_facenum[mid])
        self.faces=m.mesh_face[fs]
        self.face_normals=m.mesh_facenormal[fs].ravel()
        self.rotation=Rotation.from_quat(m.mesh_quat[mid][[1,2,3,0]]).as_matrix()
        self.offset=m.mesh_pos[mid]
        v=m.mesh_vert[self.sl]@self.rotation.T+self.offset
        err,self.indices=cKDTree(self.vertices[0]-self.pelvis[0]).query(v)
        assert err.max()<.0001,err.max()
        self.trayids=[m.joint(f'tray_{i+1}_free').qposadr[0] for i in range(3)]
        self.set_time(0)

    def set_time(self,seconds):
        m,d=self.model,self.data
        frame=np.clip(seconds*self.rate,0,len(self.vertices)-1)
        i=int(frame);j=min(i+1,len(self.vertices)-1);u=frame-i
        pelvis=(1-u)*self.pelvis[i]+u*self.pelvis[j]
        v=((1-u)*self.vertices[i,self.indices]+u*self.vertices[j,self.indices]-pelvis-self.offset)@self.rotation
        m.mesh_vert[self.sl]=v
        a,b,c=v[self.faces].transpose(1,0,2)
        normals=np.cross(b-a,c-a);count=self.nl.stop-self.nl.start
        vn=np.stack([np.bincount(self.face_normals,weights=np.repeat(normals[:,k],3),minlength=count) for k in range(3)],axis=1)
        m.mesh_normal[self.nl]=vn/np.maximum(np.linalg.norm(vn,axis=1,keepdims=True),1e-10)
        d.mocap_pos[self.body_id]=pelvis
        for k,addr in enumerate(self.trayids):
            d.qpos[addr:addr+3]=(1-u)*self.trays[i,k]+u*self.trays[j,k]
        mujoco.mj_forward(m,d)

    def camera(self,cam):
        cam.type=mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:]=[-1.02,-.87,.79];cam.distance=5.05;cam.azimuth=61;cam.elevation=-26

if __name__=='__main__':
    import mujoco.viewer
    ep=Episode()
    with mujoco.viewer.launch_passive(ep.model,ep.data) as viewer:
        ep.camera(viewer.cam);start=time.perf_counter()
        while viewer.is_running():
            t=(time.perf_counter()-start)%(638/30)
            with viewer.lock():ep.set_time(t)
            viewer.update_mesh(ep.mesh_id);viewer.sync()
            time.sleep(1/50)
