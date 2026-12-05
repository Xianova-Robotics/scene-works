import bpy,numpy as np,os
s=bpy.context.scene;s.frame_set(1);ch=bpy.data.objects['upper'];cv=np.diag([1,-1,-1,1])@np.array(s.camera.matrix_world.inverted());mesh=ch.data;mesh.calc_loop_triangles()
verts=np.array([v.co[:] for v in mesh.vertices]);faces=np.array([f.vertices[:] for f in mesh.loop_triangles]);mats=[]
for i in range(192):
 s.frame_set(i+1);mats.append(cv@np.array(ch.matrix_world))
np.savez(os.environ['HAND_WORK']+'/chair_geo.npz',verts=verts,faces=faces,mats=mats)
