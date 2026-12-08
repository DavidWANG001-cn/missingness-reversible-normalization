from pathlib import Path
import os,sys,json,time,hashlib,datetime,math,importlib.util,ctypes
import numpy as np
import torch
from torch import nn
from types import SimpleNamespace
R=Path(__file__).resolve().parent;P=R.parents[1];O=P/'results/task031';D=R/'data'
torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.benchmark=False
L=H=96;C=862;EPS=1e-5;BATCH=32;SEEDS=[2301,2302,2303];RATES=[29,48,67];CONDS=['clean','point','block','early','middle','late'];METHODS=['M0','M1','M2','M3','M4_0','M4_8','M4_32','M4_96']
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def load(p):return json.loads(Path(p).read_text(encoding='utf8'))
def save(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False,default=lambda q:q.tolist() if isinstance(q,np.ndarray) else q.item() if isinstance(q,np.generic) else str(q)),encoding='utf8')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
def sync():torch.cuda.synchronize()
def check_budget():
 start=load(R/'task_start.json');assert (datetime.datetime.now(datetime.timezone.utc)-datetime.datetime.fromisoformat(start['UTC'])).total_seconds()<72*3600,'total elapsed budget'
 b=load(R/'budget.json') if (R/'budget.json').exists() else {};assert b.get('GPU_wall_upper_s',0)<43200,'GPU wall budget'
def rss_mib():
 class COUNTERS(ctypes.Structure):_fields_=[('cb',ctypes.c_ulong),('PageFaultCount',ctypes.c_ulong),('PeakWorkingSetSize',ctypes.c_size_t),('WorkingSetSize',ctypes.c_size_t),('QuotaPeakPagedPoolUsage',ctypes.c_size_t),('QuotaPagedPoolUsage',ctypes.c_size_t),('QuotaPeakNonPagedPoolUsage',ctypes.c_size_t),('QuotaNonPagedPoolUsage',ctypes.c_size_t),('PagefileUsage',ctypes.c_size_t),('PeakPagefileUsage',ctypes.c_size_t)]
 q=COUNTERS();q.cb=ctypes.sizeof(q);handle=ctypes.windll.kernel32.GetCurrentProcess;handle.restype=ctypes.c_void_p;fun=ctypes.windll.psapi.GetProcessMemoryInfo;fun.argtypes=[ctypes.c_void_p,ctypes.POINTER(COUNTERS),ctypes.c_ulong]
 if not fun(handle(),ctypes.byref(q),q.cb):raise OSError('GetProcessMemoryInfo failed')
 return q.WorkingSetSize/2**20
def state_sha(m):
 h=hashlib.sha256()
 for k,v in m.state_dict().items():h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()
def origin_array(role):
 a,b,s={'train':(96,12280,12),'validation':(12280,14035,24),'test':(14035,17544,24)}[role]
 return np.arange(a,b-H+1,s,dtype=np.int64)
def seed_for(seed,role,d,kind=0):return 3100000+seed+{'train':0,'validation':100000,'test':200000}[role]+d*1000+kind*1000000
def generate_packed(N,d,seed):
 rng=np.random.default_rng(seed);point=np.empty((N,C,12),np.uint8);block=np.empty_like(point)
 for start in range(0,N,32):
  n=min(32,N-start);k=n*C;z=np.zeros((k,L),bool);ix=np.argpartition(rng.random((k,L),dtype=np.float32),d-1,axis=1)[:,:d];z[np.arange(k)[:,None],ix]=True;point[start:start+n]=np.packbits(~z,axis=1).reshape(n,C,12)
  gone=np.zeros((k,L),bool);counts=np.zeros(k,np.int16);pos=np.arange(L)[None,:];loops=0
  while (counts<d).any():
   active=np.flatnonzero(counts<d);s=rng.integers(0,L,size=len(active));length=rng.integers(8,25,size=len(active));fresh=(pos>=s[:,None])&(pos<(s+length)[:,None])&~gone[active];keep=fresh&(fresh.cumsum(1)<=(d-counts[active])[:,None]);gone[active]|=keep;counts[active]+=keep.sum(1).astype(np.int16);loops+=1;assert loops<10000
  assert np.all(gone.sum(1)==d);block[start:start+n]=np.packbits(~gone,axis=1).reshape(n,C,12)
 return point,block
class Bank:
 def __init__(self,role,seed,d):
  if role=='test':assert (R/'test_opened.json').exists() and (R/'all_training_and_selection_frozen.json').exists()
  self.role=role;self.seed=seed;self.d=d;self.origins=origin_array(role);self.z=np.load(D/('scaled_full_AFTER_TEST.npy' if role=='test' else 'train_validation_scaled.npy'),mmap_mode='r');self.point=np.load(D/f'masks_{role}_{seed}_{d}_point.npy',mmap_mode='r');self.block=np.load(D/f'masks_{role}_{seed}_{d}_block.npy',mmap_mode='r')
 def mask(self,ix,conditions):
  ix=np.asarray(ix);m=np.ones((len(ix),L,C),bool);conditions=np.full(len(ix),conditions) if np.isscalar(conditions) else np.asarray(conditions)
  for k in range(1,6):
   a=np.flatnonzero(conditions==k)
   if not len(a):continue
   if k in [1,2]:m[a]=np.unpackbits((self.point if k==1 else self.block)[ix[a]],axis=2).transpose(0,2,1).astype(bool)
   else:
    s={3:0,4:{29:34,48:24,67:14}[self.d],5:L-self.d}[k];m[a,s:s+self.d,:]=False
  assert np.all(m.sum(1)==np.where(conditions[:,None]==0,96,96-self.d))
  return m
 def batch(self,ix,conditions,targets=True):
  ix=np.asarray(ix);orig=self.origins[ix];clean=np.array(self.z[orig[:,None]+np.arange(-L,0)],copy=True);mask=self.mask(ix,conditions)
  x=torch.as_tensor(clean,device='cuda');m=torch.as_tensor(mask,device='cuda');pos=torch.arange(L,device='cuda')[None,:,None];last=torch.cummax(torch.where(m,pos,-1),dim=1).values;filled=torch.where(last>=0,torch.gather(x,1,last.clamp_min(0).expand(-1,-1,C)),0)
  y=None
  if targets:y=torch.as_tensor(np.array(self.z[orig[:,None]+np.arange(H)],copy=True),device='cuda')
  return filled,m,y,x
spec=importlib.util.spec_from_file_location('task031_vendor_dlinear',R/'vendor/DLinear.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
class Model(nn.Module):
 def __init__(self,method):
  super().__init__();a=np.load(D/'train_stats.npz');self.method=method;self.kappa=int(method.split('_')[1]) if '_' in method else 0;self.base=mod.Model(SimpleNamespace(seq_len=L,pred_len=H,individual=False,enc_in=C))
  for name,key in [('train_mu','train_mu'),('train_second','train_second'),('floor','floor')]:self.register_buffer(name,torch.tensor(a[key],dtype=torch.float32)[None,None,:])
 def statistics(self,x,mask):
  if self.method=='M0':return torch.zeros_like(x[:,:1]),torch.ones_like(x[:,:1])
  n=mask.sum(1,keepdim=True);supported=n>=2
  if self.method.startswith('M4'):
   den=n.clamp_min(1);obs=torch.where(mask,x,0);mu=obs.sum(1,keepdim=True)/den;second=obs.square().sum(1,keepdim=True)/den;lam=n/(n+self.kappa) if self.kappa else (n>0).float();mu=lam*mu+(1-lam)*self.train_mu;second=lam*second+(1-lam)*self.train_second;sd=torch.sqrt((second-mu.square()).clamp_min(0)+EPS);return mu.detach(),sd.detach()
  if self.method=='M1':mu=x.mean(1,keepdim=True);var=x.var(1,unbiased=False,keepdim=True)
  else:obs=torch.where(mask,x,0);mu=obs.sum(1,keepdim=True)/(n+EPS);var=torch.where(mask,(obs-mu).square(),0).sum(1,keepdim=True)/(n+EPS)
  sd=torch.sqrt(var+EPS)
  if self.method=='M3':sd=torch.maximum(sd,self.floor)
  return torch.where(supported,mu,0).detach(),torch.where(supported,sd,1).detach()
 def details(self,x,mask,stats=None):
  mu,sd=self.statistics(x,mask) if stats is None else stats;q=self.base((x-mu)/sd);return q*sd+mu,q,mu,sd
 def forward(self,x,mask):return self.details(x,mask)[0]
def affine(m):
 avg=np.zeros((L,L),np.float64)
 for i in range(L):
  for j in range(-12,13):avg[i,np.clip(i+j,0,95)]+=1/25
 a=m.base.state_dict();ws=a['Linear_Seasonal.weight'].cpu().numpy().astype(np.float64);wt=a['Linear_Trend.weight'].cpu().numpy().astype(np.float64);b=(a['Linear_Seasonal.bias']+a['Linear_Trend.bias']).cpu().numpy().astype(np.float64);W=ws@(np.eye(L)-avg)+wt@avg;return W,b,1-W.sum(1)
@torch.inference_mode()
def validation(m,bank):
 vals=[]
 for k in range(6):
  total=0.;count=0
  for j in range(0,len(bank.origins),BATCH):
   x,mask,y,_=bank.batch(np.arange(j,min(j+BATCH,len(bank.origins))),k);err=(m(x,mask).double()-y.double());total+=float(err.square().sum());count+=err.numel()
  vals.append(total/count)
 return vals
