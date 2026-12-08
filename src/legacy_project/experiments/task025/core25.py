import sys,os,json,time,hashlib
from pathlib import Path
R=Path(__file__).resolve().parent;P=R.parents[1];O=P/'results/task025';OLD=P/'experiments/task023';sys.path.insert(0,str(OLD))
from core import Forecast,predict,model_statistics,state_sha,sync
import numpy as np,torch
os.environ['MPLCONFIGDIR']=str(R/'mpl_cache');DEVICE='cuda'
CONDS=['clean','point30','block30','early','middle','late']
def load(f):return json.loads(Path(f).read_text(encoding='utf8'))
def save(f,v):Path(f).parent.mkdir(parents=True,exist_ok=True);Path(f).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item() if isinstance(x,np.generic) else str(x)),encoding='utf8')
def sha(f):
 h=hashlib.sha256()
 with Path(f).open('rb') as s:
  for b in iter(lambda:s.read(2**20),b''):h.update(b)
 return h.hexdigest()
def masks(shape,seed):
 rng=np.random.default_rng(seed);out={}
 for cond in CONDS:
  m=np.ones(shape,bool)
  if cond in ['early','middle','late']:s={'early':0,'middle':34,'late':67}[cond];m[:,s:s+29]=False
  if cond in ['point30','block30']:
   for i in range(shape[0]):
    for c in range(shape[2]):
     if cond=='point30':m[i,rng.choice(96,29,replace=False),c]=False
     else:
      while (~m[i,:,c]).sum()<29:
       s=int(rng.integers(96));ix=np.arange(s,min(s+int(rng.integers(8,25)),96));ix=ix[m[i,ix,c]];m[i,ix[:29-int((~m[i,:,c]).sum())],c]=False
  out[cond]=m
 return out
def locf(x,m):
 v=np.where(m,x,0).astype(np.float32);ix=np.maximum.accumulate(np.where(m,np.arange(96)[None,:,None],-1),axis=1);return np.where(ix>=0,np.take_along_axis(v,np.maximum(ix,0),axis=1),0).astype(np.float32)
class Model(Forecast):
 def __init__(self,bone,C,method,floor,mu,second,kappa):
  super().__init__(bone,C,'N'+method[1] if method!='M4' else 'N2',floor);self.method=method;self.kappa=kappa;self.register_buffer('train_mu',torch.tensor(mu,dtype=torch.float32)[None,None,:]);self.register_buffer('train_second',torch.tensor(second,dtype=torch.float32)[None,None,:])
 def statistics(self,x,mask):
  if self.method!='M4':return super().statistics(x,mask)
  n=mask.sum(1,keepdim=True);den=n.clamp_min(1);obs=torch.where(mask,x,0);mu=obs.sum(1,keepdim=True)/den;second=obs.square().sum(1,keepdim=True)/den;lam=n/(n+self.kappa) if self.kappa else (n>0).float();mu=lam*mu+(1-lam)*self.train_mu;second=lam*second+(1-lam)*self.train_second;sd=torch.sqrt((second-mu.square()).clamp_min(0)+1e-5);return mu.detach(),sd.detach()
def data(ds,seed,exploration=False):
 a=np.load(OLD/'data'/ds/'prepared.npz');z=a['scaled'];b=load(OLD/'data_manifest.json');end=next(q['boundaries'][0] for q in b if q['dataset']==ds);mu=np.nanmean(z[:end],0,dtype=np.float64);second=np.nanmean(z[:end].astype(np.float64)**2,0);roles=['exploration'] if exploration else ['train','validation'];bank={}
 for role in roles:
  f=R/'data'/ds/f'{seed}_{role}.npz'
  if f.exists():v=np.load(f);bank[role]={k:v[k] for k in v.files};continue
  o=a[role+'_origins'];x=np.stack([z[t-96:t] for t in o]);y=np.stack([z[t:t+96] for t in o]);mm=masks(x.shape,250000+seed+{'train':0,'validation':10000,'exploration':20000}[role]);v={'clean':x,'targets':y,'origins':o}
  for k,c in enumerate(CONDS):v[f'x{k}']=locf(x,mm[c]);v[f'm{k}']=mm[c]
  f.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(f,**v);bank[role]=v
 return a,bank,mu,second
