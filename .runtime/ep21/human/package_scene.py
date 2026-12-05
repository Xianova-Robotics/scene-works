from pathlib import Path
import os
import sys
from shutil import copyfile
from zipfile import ZipFile
import xml.etree.ElementTree as ET
import numpy as np
from scene_output import SCENES, output_directory

out = output_directory(sys.argv[1:])
with ZipFile(os.environ.get('EP21_SCENE_ZIP', SCENES/'ep21_tray_scene_mjcf.zip')) as z:
 for name in z.namelist():
  if name.startswith('mujoco/') and not name.endswith('/'):
   dest=(out/name).resolve()
   if not dest.is_relative_to((out/'mujoco').resolve()): raise ValueError(f'Invalid scene path: {name}')
   dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(z.read(name))
d=np.load(out/'motion.npz');pos=d['joints'][0,0];v=d['vertices'][0]-pos;faces=d['faces'];asset=out/'mujoco/meshes/person.obj'
with asset.open('w') as f:
 np.savetxt(f,v,fmt='v %.8f %.8f %.8f');np.savetxt(f,faces+1,fmt='f %d %d %d')
tree=ET.parse(out/'mujoco/scene.xml');root=tree.getroot()
ET.SubElement(root.find('asset'),'mesh',dict(name='episode_person_mesh',file='person.obj',smoothnormal='true',inertia='shell'))
body=ET.SubElement(root.find('worldbody'),'body',dict(name='episode_person',mocap='true',pos=' '.join(map(str,pos))))
ET.SubElement(body,'geom',dict(name='episode_person_vis',type='mesh',mesh='episode_person_mesh',rgba='.88 .46 .25 1',contype='0',conaffinity='0',group='1'))
tree.write(out/'mujoco/scene_human.xml',encoding='utf-8',xml_declaration=True)

if not (out/'replay.py').exists():
 copyfile(Path(__file__).with_name('replay.py'), out/'replay.py')
