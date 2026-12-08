import os,sys,pathlib,json,hashlib,time,importlib.util
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
R=pathlib.Path(__file__).resolve().parents[2];E=R/'experiments/task013';O=R/'results/task013';L=R/'logs/task013';F=R/'figures/task013'
sys.path.insert(0,str(R/'experiments/task010/deps'))
import numpy as np
import torch
from threadpoolctl import threadpool_limits
threadpool_limits(4);torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.benchmark=False
CFG=json.loads((E/'protocol.json').read_text(encoding='utf-8'));DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
def save(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def sync():
 if DEVICE=='cuda':torch.cuda.synchronize()
def load(ds):
 src=R/'experiments/task005'/(ds+('_qc' if ds=='Weather' else '')+'_data.npz');v=np.load(src)['values'].copy();b=CFG['datasets'][ds];mu=np.nanmean(v[:b[0]],0,dtype=np.float64);sd=np.maximum(np.nanstd(v[:b[0]],0,dtype=np.float64),1e-8);z=((v-mu)/sd).astype(np.float32)
 old=read(R/'experiments/task007'/f'{ds}_data.json');info=dict(dataset=ds,source=str(src.relative_to(R)),source_sha256=sha(src),raw_sha256=old['raw_sha256'],variables=v.shape[1],rows=len(v),boundaries=b,normalizer_fit=[0,b[0]],status='all exploratory previously inspected source',sample_interval_ns=old['sample_interval_ns']);np.savez_compressed(E/f'{ds}_data.npz',scaled=z,mean=mu,std=sd)
 return z,info
def origins(z,lo,hi,stride):
 o=np.arange(max(96,lo),hi-96+1,stride);bad=np.r_[0,np.cumsum(~np.isfinite(z).all(1))];return o[(bad[o+96]-bad[o-96])==0]
def make_model(C,kind='DLinear'):
 from types import SimpleNamespace
 if kind=='DLinear':
  spec=importlib.util.spec_from_file_location('reviewed_task013_dlinear',R/'experiments/task005/vendor/dlinear/models/DLinear.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m.Model(SimpleNamespace(seq_len=96,pred_len=96,individual=False,enc_in=C))
 raise ValueError(kind)
def train_base(ds,z,seed):
 folder=E/'base'/f'{ds}_{seed}';folder.mkdir(parents=True,exist_ok=True);b=CFG['datasets'][ds];tr=origins(z,96,b[0],4 if ds=='ETTh1' else 12);va=origins(z,b[0],b[1],24);X=np.stack([z[o-96:o] for o in tr]);Y=np.stack([z[o:o+96] for o in tr]);VX=np.stack([z[o-96:o] for o in va]);VY=np.stack([z[o:o+96] for o in va]);torch.manual_seed(seed);m=make_model(z.shape[1]).to(DEVICE);opt=torch.optim.Adam(m.parameters(),lr=.001);best=np.inf;stale=0;t=time.perf_counter();batch=128
 if DEVICE=='cuda':torch.cuda.reset_peak_memory_stats()
 epochs=[];updates=0
 for epoch in range(20):
  m.train();order=np.random.default_rng(seed+epoch).permutation(len(X));total=0
  for j in range(0,len(X),batch):
   ix=order[j:j+batch];xx=torch.from_numpy(X[ix]).to(DEVICE);yy=torch.from_numpy(Y[ix]).to(DEVICE);opt.zero_grad(set_to_none=True);loss=(m(xx)-yy).square().mean();assert torch.isfinite(loss);loss.backward();opt.step();updates+=1;total+=float(loss.detach())*len(ix)
   if DEVICE=='cuda' and torch.cuda.max_memory_allocated()>6*1024**3:
    oldbatch=batch;batch=max(8,batch//2);save(folder/'memory_adjustment.json',dict(old_batch=oldbatch,new_batch=batch,reason='6GB soft limit exceeded'))
  pred=predict(m,VX);vm=float(np.square(pred.astype(np.float64)-VY).mean());epochs.append(dict(epoch=epoch+1,train_MSE=total/len(X),validation_MSE=vm,updates=updates))
  if vm<best-1e-6:best=vm;stale=0;torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),seed=seed,epoch=epoch+1,updates=updates),folder/'best.pt')
  else:stale+=1
  if epoch==0 or (epoch+1)%5==0:print(ds,seed,'epoch',epoch+1,'baseval',round(vm,5),flush=True)
  if epoch>=4 and stale>=4:break
 sync();seconds=time.perf_counter()-t;peak=torch.cuda.max_memory_allocated() if DEVICE=='cuda' else 0;m.load_state_dict(torch.load(folder/'best.pt',map_location=DEVICE,weights_only=True)['model']);m.eval()
 for p in m.parameters():p.requires_grad_(False)
 info=dict(dataset=ds,seed=seed,epochs=len(epochs),fit_seconds=seconds,peak_gpu_bytes=peak,parameters=sum(p.numel() for p in m.parameters()),trainable_after_freeze=0,train_windows=len(tr),validation_windows=len(va),device=DEVICE,precision='float32',batch_size=batch,checkpoint_sha256=sha(folder/'best.pt'));save(folder/'epochs.json',epochs);save(folder/'summary.json',info);return m,info
def predict(m,X):
 m.eval();out=[]
 with torch.inference_mode():
  for j in range(0,len(X),128):out.append(m(torch.from_numpy(X[j:j+128]).to(DEVICE)).cpu().numpy())
 return np.concatenate(out)
def mask(z,b,rate,kind,seed):
 rng=np.random.default_rng(seed);M=np.zeros(z.shape,dtype=bool)
 for lo,hi in zip([0]+b[:-1],b):
  for c in range(z.shape[1]):
   valid=np.flatnonzero(np.isfinite(z[lo:hi,c]));n=int(round(rate*len(valid)))
   if kind=='point':M[lo+rng.choice(valid,n,replace=False),c]=True
   elif kind=='block':
    left=n;attempt=0
    while left:
     length=left if left<=24 else int(rng.integers(8,25))
     if 0<left-length<8:length-=8-(left-length)
     assert 8<=length<=24
     s=int(rng.integers(lo,hi-length+1));attempt+=1
     if not M[max(0,s-1):min(len(z),s+length+1),c].any() and np.isfinite(z[s:s+length,c]).all():M[s:s+length,c]=True;left-=length
     if attempt>100000:raise RuntimeError('block mask placement failed')
   assert M[lo:hi,c].sum()==n
 return M
def fill(z,M,strategy):
 valid=(~M)&np.isfinite(z);out=np.where(valid,z,0).astype(np.float32)
 if strategy=='ffill':
  ix=np.maximum.accumulate(np.where(valid,np.arange(len(z))[:,None],-1),axis=0);out=np.where(ix>=0,np.take_along_axis(out,np.maximum(ix,0),axis=0),0).astype(np.float32)
 return out
def quality(M,o):
 w=np.stack([M[t-96:t] for t in o]);rate=w.mean(1);last=np.zeros_like(rate);longest=np.zeros_like(rate);run=np.zeros_like(rate)
 for j in range(96):run=np.where(w[:,j],run+1,0);longest=np.maximum(longest,run)
 last=run
 return np.stack([rate,longest/96,last/96],axis=-1).astype(np.float32)
def context(X,P,o,ds):
 N,H,C=P.shape;lead=np.broadcast_to((np.arange(96)+1)[None,:,None]/96,P.shape);last=np.broadcast_to(X[:,-1,None,:],P.shape);mean=np.broadcast_to(X.mean(1)[:,None],P.shape);sd=np.broadcast_to(X.std(1)[:,None],P.shape);trend=np.broadcast_to(((X[:,-24:].mean(1)-X[:,:24].mean(1))/72)[:,None],P.shape);period=24 if ds=='ETTh1' else 144;phase=2*np.pi*(o%period)/period;sn=np.broadcast_to(np.sin(phase)[:,None,None],P.shape);cs=np.broadcast_to(np.cos(phase)[:,None,None],P.shape)
 return np.stack([P,lead,last,mean,sd,trend,sn,cs],-1).astype(np.float32)
def residual_history(P,Y,o,availability,delay=0):
 N,H,C=P.shape;obs=np.where(availability,Y-P,0);f=np.zeros((N,H,C,5),np.float32);source=np.full((N,H,C),-1,np.int32);means=np.zeros_like(P);ewout=np.zeros_like(P);rlsout=np.zeros_like(P)
 # Separate state for every lead and variable; only labels revealed strictly before issue may enter.
 for h in range(H):
  pointer=0;count=np.zeros(C);total=np.zeros(C);ew=np.zeros(C);latest=np.zeros(C);last3=np.zeros((3,C));n3=np.zeros(C,dtype=int);lastsource=np.full(C,-1);beta=np.zeros((C,2));cov=np.broadcast_to(np.eye(2)*10,(C,2,2)).copy()
  for i,t in enumerate(o):
   while pointer<N and o[pointer]+h+delay<t:
    j=pointer;valid=availability[j,h];v=obs[j,h];x=np.stack([np.ones(C),f[j,h,:,0]],1);px=np.einsum('cij,cj->ci',cov,x);gain=px/(.99+np.sum(x*px,1))[:,None];err=v-np.sum(x*beta,1);nb=beta+gain*err[:,None];nc=(cov-np.einsum('ci,cj->cij',gain,np.einsum('ci,cij->cj',x,cov)))/.99;beta=np.where(valid[:,None],nb,beta);cov=np.where(valid[:,None,None],nc,cov)
    count+=valid;total+=np.where(valid,v,0);ew=np.where(valid,np.where(count==1,v,.8*ew+.2*v),ew);latest=np.where(valid,v,latest)
    for c in np.flatnonzero(valid):last3[n3[c]%3,c]=v[c];n3[c]+=1;lastsource[c]=j
    pointer+=1
   has=count>0;age=np.where(has,(t-(o[np.maximum(lastsource,0)]+h+delay))/96,0);mean3=last3.sum(0)/np.maximum(1,np.minimum(n3,3));f[i,h]=np.stack([latest,ew,mean3,has,age],-1);source[i,h]=lastsource;means[i,h]=np.divide(total,count,out=np.zeros(C),where=has);ewout[i,h]=ew;rlsout[i,h]=np.sum(beta*np.stack([np.ones(C),latest],1),1)
 return f,source,{'historical_mean':np.clip(means,-3,3),'EWMA':np.clip(ewout,-3,3),'RLS':np.clip(rlsout,-3,3)}
def ridge_fit_predict(X,Rtarget,trainmask,valmask):
 flat=X.reshape(-1,X.shape[-1]);r=Rtarget.ravel();tr=trainmask.ravel();va=valmask.ravel();tx=flat[tr].astype(np.float64);mu=tx.mean(0);sd=np.maximum(tx.std(0),1e-6);tx=(tx-mu)/sd;vx=(flat[va]-mu)/sd;ym=r[tr].mean();ty=r[tr]-ym;gram=tx.T@tx;rhs=tx.T@ty;best=None;logs=[];start=time.perf_counter()
 for alpha in [1.,10.,100.]:
  beta=np.linalg.solve(gram+alpha*np.eye(len(mu)),rhs);v=np.clip(vx@beta+ym,-3,3);loss=float(np.square(v-r[va]).mean());logs.append(dict(alpha=alpha,validation_residual_MSE=loss))
  if best is None or loss<best[0]:best=(loss,beta,alpha)
 delta=np.clip(((flat-mu)/sd)@best[1]+ym,-3,3).reshape(Rtarget.shape).astype(np.float32)
 return delta,dict(alpha=best[2],beta=best[1].tolist(),mean=mu.tolist(),std=sd.tolist(),intercept=float(ym),effective_features=len(mu),parameters=len(mu)+1,train_rows=int(tr.sum()),validation_rows=int(va.sum()),fit_seconds=time.perf_counter()-start,selection_scores=logs)
def metrics(P,Y):
 e=P.astype(np.float64)-Y;a=np.abs(e);mse=float(np.square(e).mean());return dict(MSE=mse,MAE=float(a.mean()),RMSE=float(np.sqrt(mse)),P90_abs=float(np.quantile(a,.9)),P95_abs=float(np.quantile(a,.95)))
