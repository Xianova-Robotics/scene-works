from pathlib import Path
import os,sys,torch
original=torch.save
def save(obj,path,*args,**kwargs):
 if isinstance(path,(str,Path)) and '/cache/' in str(path) and str(path).endswith('.pth'):
  fd=os.memfd_create('table-rack-match');os.symlink('/proc/self/fd/'+str(fd),path)
  with os.fdopen(os.dup(fd),'wb') as f:original(obj,f,*args,**kwargs)
 else:original(obj,path,*args,**kwargs)
torch.save=save
script=Path('mast3r/run_mast3r.py')
sys.path.insert(0,str(script.parent.resolve()))
source=script.read_text().replace("_outdir = './tmp'","_outdir = '../../.runtime/ep21/start-temp'")
exec(compile(source,str(script),'exec'),dict(__name__='__main__',__file__=str(script.resolve())))
