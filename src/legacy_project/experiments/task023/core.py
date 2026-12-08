from common import *
import torch,importlib.util
from torch import nn
from types import SimpleNamespace
torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.benchmark=False
L=H=96;EPS=1e-5;CONDITIONS=['clean','point10','point30','block10','block30'];IMPUTERS=['mean','ffill']
def sync():
 if torch.cuda.is_available():torch.cuda.synchronize()
def state_sha(model):
 h=hashlib.sha256()
 for name,v in model.state_dict().items():h.update(name.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()
def backbone(kind,C):
 if kind=='DLinear':
  f=P/'experiments/task005/vendor/dlinear/models/DLinear.py';sp=importlib.util.spec_from_file_location('reviewed_task023_dlinear',f);mod=importlib.util.module_from_spec(sp);sp.loader.exec_module(mod);return mod.Model(SimpleNamespace(seq_len=L,pred_len=H,individual=False,enc_in=C))
 sys.path.insert(0,str(P/'experiments/task005/vendor/patchtst'));from layers.PatchTST_backbone import PatchTST_backbone
 return PatchTST_backbone(c_in=C,context_window=L,target_window=H,patch_len=16,stride=8,n_layers=2,d_model=32,n_heads=4,d_ff=64,norm='BatchNorm',dropout=.1,attn_dropout=0.,head_dropout=0.,padding_patch='end',revin=False,affine=False,subtract_last=False)
class Forecast(nn.Module):
 def __init__(self,kind,C,norm,floor):
  super().__init__();self.kind=kind;self.normalization=norm;self.base=backbone(kind,C);self.register_buffer('floor',torch.as_tensor(floor,dtype=torch.float32)[None,None,:]);self.affine=False
 def statistics(self,x,mask):
  if self.normalization=='N0':return torch.zeros_like(x[:,:1]),torch.ones_like(x[:,:1])
  n=mask.sum(1,keepdim=True);supported=n>=2
  if self.normalization=='N1':mu=x.mean(1,keepdim=True);var=x.var(1,unbiased=False,keepdim=True)
  else:
   observed=torch.where(mask,x,torch.zeros_like(x));mu=observed.sum(1,keepdim=True)/(n+EPS);var=torch.where(mask,(observed-mu).square(),torch.zeros_like(x)).sum(1,keepdim=True)/(n+EPS)
  scale=torch.sqrt(var+EPS)
  if self.normalization=='N3':scale=torch.maximum(scale,self.floor)
  # Predeclared low support fallback in common train-standardized coordinates.
  return torch.where(supported,mu,torch.zeros_like(mu)).detach(),torch.where(supported,scale,torch.ones_like(scale)).detach()
 def with_statistics(self,x,mu,scale):
  z=(x-mu)/scale
  p=self.base(z) if self.kind=='DLinear' else self.base(z.transpose(1,2)).transpose(1,2)
  return p*scale+mu
 def forward(self,x,mask):return self.with_statistics(x,*self.statistics(x,mask))
def fill_timeline(z,missing,imputer):
 valid=(~missing)&np.isfinite(z);v=np.where(valid,z,0).astype(np.float32)
 if imputer=='ffill':
  ix=np.maximum.accumulate(np.where(valid,np.arange(len(z))[:,None],-1),axis=0);v=np.where(ix>=0,np.take_along_axis(v,np.maximum(ix,0),axis=0),0).astype(np.float32)
 return v,valid
def data_bank(ds,seed):
 a=np.load(R/'data'/ds/'prepared.npz');z=a['scaled'];m=np.load(R/'data'/ds/f'masks_{seed}.npz');origins={key:a[key+'_origins'] for key in ['train','validation','exploration']};bank={}
 for ci,cond in enumerate(CONDITIONS):
  for ii,imp in enumerate(IMPUTERS):
   v,valid=fill_timeline(z,m[cond],imp);entry={}
   for role,o in origins.items():entry[role]=(np.stack([v[t-L:t] for t in o]),np.stack([valid[t-L:t] for t in o]))
   bank[2*ci+ii]=entry
 targets={role:np.stack([z[t:t+H] for t in o]) for role,o in origins.items()};clean={role:np.stack([z[t-L:t] for t in o]) for role,o in origins.items()}
 return a,bank,targets,clean
@torch.inference_mode()
def predict(model,x,mask,device,batch=128,stats=None):
 model.eval();out=[]
 for j in range(0,len(x),batch):
  xx=torch.as_tensor(x[j:j+batch],device=device);mm=torch.as_tensor(mask[j:j+batch],device=device)
  p=model(xx,mm) if stats is None else model.with_statistics(xx,torch.as_tensor(stats[0][j:j+batch],device=device),torch.as_tensor(stats[1][j:j+batch],device=device));out.append(p.cpu().numpy())
 return np.concatenate(out)
def model_statistics(model,x,mask,device):
 with torch.inference_mode():mu,sd=model.statistics(torch.as_tensor(x,device=device),torch.as_tensor(mask,device=device))
 return mu.cpu().numpy(),sd.cpu().numpy()
