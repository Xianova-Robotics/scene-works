import runpy,sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import model.inputs as mi
standard=mi.load_aria_intrinsics
def calibrated(path,n,crop):
 assert not crop
 K=standard(path,n,crop).clone()
 K[:,0,0]=K[:,1,1]=154/352
 return K
mi.load_aria_intrinsics=calibrated
runpy.run_path('run/optimize.py',run_name='__main__')
