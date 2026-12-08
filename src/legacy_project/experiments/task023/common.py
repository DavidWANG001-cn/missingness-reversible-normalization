from pathlib import Path
import os,sys,json,time,hashlib,datetime
R=Path(__file__).resolve().parent;P=R.parents[1];O=P/'results/task023'
os.environ['PYTHONDONTWRITEBYTECODE']='1';os.environ['NUMBA_CACHE_DIR']=str(R/'numba_cache');os.environ['MPLCONFIGDIR']=str(R/'mpl_cache');os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import numpy as np
def load(p):return json.loads(Path(p).read_text(encoding='utf8'))
def save(p,v):Path(p).parent.mkdir(parents=True,exist_ok=True);Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item() if isinstance(x,np.generic) else str(x)),encoding='utf8')
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
