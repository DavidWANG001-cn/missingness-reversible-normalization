import time,sys,os,json,gc
from pathlib import Path
START=time.perf_counter();R=Path(__file__).resolve().parent;P=R.parents[1];O=P/'results/task024';OLD=P/'experiments/task023'
sys.path.insert(0,str(OLD));from core import Forecast,fill_timeline,predict,model_statistics,sha
import numpy as np,torch
os.environ['MPLCONFIGDIR']=str(R/'mpl_cache');DEVICE='cuda';torch.set_num_threads(4)
def load(f):return json.loads(Path(f).read_text(encoding='utf8'))
def save(f,v):Path(f).parent.mkdir(parents=True,exist_ok=True);Path(f).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item() if isinstance(x,np.generic) else str(x)),encoding='utf8')
protocol=load(R/'protocol.json');rows=load(R/'rows.json') if (R/'rows.json').exists() else [];structure=load(R/'structure_rows.json') if (R/'structure_rows.json').exists() else [];cache={};checks=[];prior_wall=load(R/'budget.json')['diagnostic_wall_s']
def guard():
 if prior_wall+time.perf_counter()-START>5200:raise TimeoutError('frozen diagnostic budget stop')
def make_mask(shape,rate,seed,pattern,finite=None):
 rng=np.random.default_rng(seed);n,c=shape;m=np.zeros(shape,bool)
 for j in range(c):
  eligible=np.arange(n) if finite is None else np.flatnonzero(finite[:,j]);count=int(round(rate*len(eligible)/100))
  if pattern=='point':m[rng.choice(eligible,count,replace=False),j]=True
  else:
   while m[:,j].sum()<count:
    start=int(rng.integers(n));length=int(rng.integers(8,25));ix=np.arange(start,min(n,start+length));ix=ix[~m[ix,j]]
    if finite is not None:ix=ix[finite[ix,j]]
    m[ix[:count-int(m[:,j].sum())],j]=True
 return m
def data(ds,seed):
 key=(ds,seed)
 if key in cache:return cache[key]
 a=np.load(OLD/'data'/ds/'prepared.npz');c=np.load(OLD/'data'/ds/f'exploration_inputs_{seed}.npz');o=a['exploration_origins'];z=a['scaled'];clean=c['clean_history_OFFLINE_ONLY'];bank=[]
 for k in range(2,10):bank.append(({'kind':'historical','rate':[0,10,30,10,30][k//2],'pattern':['clean','point','point','block','block'][k//2],'imputer':['mean','ffill'][k%2],'old_key':k},c[f'filled_{k}'],c[f'observed_{k}']))
 for rate in [20,50,70,90]:
  for pat in ['point','block']:
   m=make_mask(z.shape,rate,240000+seed+rate,pat,np.isfinite(z));np.savez_compressed(R/'inputs'/f'{ds}_{seed}_{rate}_{pat}_mask.npz',missing=m,origins=o)
   for imp in ['mean','ffill']:
    v,valid=fill_timeline(z,m,imp);bank.append(({'kind':'pressure','rate':rate,'pattern':pat,'imputer':imp,'old_key':None},np.stack([v[t-96:t] for t in o]),np.stack([valid[t-96:t] for t in o])))
 for pos,start in [('early',0),('middle',34),('late',67)]:
  mask=np.ones_like(clean,bool);mask[:,start:start+29]=False
  for imp in ['mean','ffill']:
   xx=np.where(mask,clean,0).astype(np.float32)
   if imp=='ffill':
    ix=np.maximum.accumulate(np.where(mask,np.arange(96)[None,:,None],-1),axis=1);xx=np.where(ix>=0,np.take_along_axis(xx,np.maximum(ix,0),axis=1),0).astype(np.float32)
   bank.append(({'kind':'position_'+pos,'rate':30,'pattern':'singleblock','imputer':imp,'old_key':None},xx,mask))
 cache[key]=(a,clean,c['targets'].astype(np.float64),o,bank);return cache[key]
@torch.inference_mode()
def forward_q(model,x,mu,sd):
 out=[]
 for j in range(0,len(x),128):
  t=torch.as_tensor((x[j:j+128]-mu[j:j+128])/sd[j:j+128],device=DEVICE);q=model.base(t) if model.kind=='DLinear' else model.base(t.transpose(1,2)).transpose(1,2);out.append(q.cpu().numpy())
 return np.concatenate(out)
def bootstrap(v):
 rng=np.random.default_rng(240024);n=len(v);ix=(rng.integers(0,n-7,size=(200,int(np.ceil(n/8)),1))+np.arange(8)[None,None,:]).reshape(200,-1)[:,:n];return np.quantile(v[ix].mean(1),[.025,.975])
def cell(model,core,meta,x,mask,clean,Y,o,mu0,s0,u):
 guard();mu1,s1=model_statistics(model,x,mask,DEVICE);q0=forward_q(model,x,mu0,s0);q1=forward_q(model,x,mu1,s1)
 p0=q0*s0+mu0;p1=q1*s1+mu1
 a0=mu0.astype(np.float64);a1=mu1.astype(np.float64);b0=s0.astype(np.float64);b1=s1.astype(np.float64);v0=q0.astype(np.float64);v1=q1.astype(np.float64)
 A=b0*(v1-v0);B=(b1-b0)*v0+a1-a0;C=(b1-b0)*(v1-v0);delta=(b1*v1+a1)-(b0*v0+a0)
 er=float(np.max(abs(delta-A-B-C)));assert er<1e-9
 fwd=float(np.max(abs(delta-(p1.astype(np.float64)-p0.astype(np.float64)))));assert np.allclose(delta,p1.astype(np.float64)-p0.astype(np.float64),atol=1e-4,rtol=1e-5)
 norms=[np.linalg.norm(v,axis=1) for v in [A,B,C,delta]];den=norms[0]+norms[1]+norms[2];cancel=np.divide(norms[3],den,out=np.full_like(den,np.nan),where=den!=0);cancel=1-cancel
 assert np.all((cancel[np.isfinite(cancel)]>=-1e-9)&(cancel[np.isfinite(cancel)]<=1+1e-9))
 inner=np.stack([(A*B).sum(1),(A*C).sum(1),(B*C).sum(1)],-1);energy_res=norms[3]**2-(norms[0]**2+norms[1]**2+norms[2]**2+2*inner.sum(-1));energy=float(np.max(abs(energy_res)));energy_roundoff_bound=1e-9+1e-12*(norms[0]**2+norms[1]**2+norms[2]**2+2*abs(inner).sum(-1));assert np.all(abs(energy_res)<=energy_roundoff_bound)
 e0=Y-p0.astype(np.float64);dp=p1.astype(np.float64)-p0.astype(np.float64);extra=(Y-p1.astype(np.float64))**2-e0**2;assert np.max(abs(extra-dp**2+2*e0*dp))<1e-9
 rep=(x-mu1)/s1-(x-mu0)/s0;obsrep=np.where(mask,rep,np.nan);n=mask.sum(1);muobs=np.sum(np.where(mask,x,0),1)/np.maximum(n,1);sdobs=np.sqrt(np.sum(np.where(mask,(x-muobs[:,None,:])**2,0),1)/np.maximum(n,1)+1e-5)
 meanshift=mu1[:,0,:]-mu0[:,0,:];scaleshift=s1[:,0,:]-s0[:,0,:];per=extra.mean((1,2));ci=bootstrap(per)
 row={**core,**meta,'MSE':float(np.mean((Y-p1)**2)),'MAE':float(np.mean(abs(Y-p1))),'P10_MSE_OFFLINE':float(np.mean(e0**2)),'extra_MSE':float(extra.mean()),'relative_extra_MSE':float(extra.mean()/np.mean(e0**2)),'extra_MAE':float(np.mean(abs(Y-p1))-np.mean(abs(Y-p0))),'extra_MSE_CI_low':float(ci[0]),'extra_MSE_CI_high':float(ci[1]),'A_L2_mean':float(norms[0].mean()),'B_L2_mean':float(norms[1].mean()),'C_L2_mean':float(norms[2].mean()),'delta_L2_mean':float(norms[3].mean()),'AB_inner_mean':float(inner[:,:,0].mean()),'AC_inner_mean':float(inner[:,:,1].mean()),'BC_inner_mean':float(inner[:,:,2].mean()),'cancellation_mean_defined':float(np.nanmean(cancel)) if np.isfinite(cancel).any() else None,'cancellation_undefined_units':int(np.isnan(cancel).sum()),'sample_channel_units':int(n.size),'observed_representation_RMSE':float(np.sqrt(np.nanmean(obsrep.astype(np.float64)**2))),'q_displacement_RMSE':float(np.sqrt(np.mean((v1-v0)**2))),'prediction_displacement_RMSE':float(np.sqrt(np.mean(dp**2))),'loss_square_mean':float(np.mean(dp**2)),'loss_interaction_mean':float(np.mean(-2*e0*dp)),'harm_fraction':float(np.mean(extra>0)),'help_fraction':float(np.mean(extra<0)),'n_obs_mean':float(n.mean()),'actual_missing_fraction':float(1-mask.mean()),'mean_abs_mu_shift':float(np.mean(abs(meanshift))),'mean_abs_scale_shift':float(np.mean(abs(scaleshift))),'dual_identity_max_abs':er,'forward_rounding_max_abs':fwd,'energy_identity_max_abs':energy,'OOD_missing_rate':meta['kind']=='pressure','origins':len(o)}
 label=f"{meta['kind']}_{meta['rate']}_{meta['pattern']}_{meta['imputer']}";dest=u/(label+'.npz');np.savez_compressed(dest,q0_OFFLINE=q0,q1=q1,mu0_OFFLINE=mu0,scale0_OFFLINE=s0,mu1=mu1,scale1=s1,origins=o,cancellation=cancel,norms=np.stack(norms,-1),inner_products=inner,n_obs=n,observed_mean=muobs,observed_scale=sdobs,mean_shift=meanshift,scale_shift=scaleshift,per_origin_extra_MSE=per,per_lead_extra_MSE=extra.mean((0,2)),per_channel_MSE=np.mean((Y-p1)**2,(0,1)),per_lead_MSE=np.mean((Y-p1)**2,(0,2)))
 row['raw_asset']=str(dest.relative_to(P));rows.append(row)
 # Position descriptors measured from the actual window mask, not nominal rate.
 miss=~mask;trailing=np.where(mask,np.arange(96)[None,:,None],-1).max(1);starts=miss&~np.concatenate([np.zeros_like(miss[:,:1]),miss[:,:-1]],1);lengths=[]
 for v in miss.transpose(0,2,1).reshape(-1,96):
  edges=np.diff(np.r_[False,v,False].astype(int));lengths.extend((np.flatnonzero(edges==-1)-np.flatnonzero(edges==1)).tolist())
 structure.append({**core,**meta,'blocks_mean':float(starts.sum(1).mean()),'block_length_mean':float(np.mean(lengths)) if lengths else 0.,'block_length_max':max(lengths,default=0),'trailing_missing_mean':float((95-trailing).mean()),'n_obs_min':int(n.min()),'n_obs_max':int(n.max()),'n_obs_mean':float(n.mean()),'mu_shift_mean':float(meanshift.mean()),'scale_shift_mean':float(scaleshift.mean()),'extra_MSE':row['extra_MSE']})
 if meta['old_key'] is not None:
  old=np.load(OLD/'runs'/core['dataset']/core['backbone']/str(core['seed'])/core['normalization']/f"decomposition_{meta['old_key']}.npz");assert np.allclose(p0,old['P10_OFFLINE'],atol=1e-5) and np.allclose(p1,old['P11'],atol=1e-5)
 return row
(R/'inputs').mkdir(exist_ok=True);(R/'raw').mkdir(exist_ok=True)
paths=sorted((OLD/'runs').glob('*/*/*/*/result.json'),key=lambda p:('PatchTST' not in str(p),str(p)))
try:
 for f in paths:
  resultmeta=load(f)
  if sum(all(r[k]==resultmeta[k] for k in ['dataset','backbone','seed','normalization']) for r in rows)==30:continue
  guard();q=load(f);core={k:q[k] for k in ['dataset','backbone','seed','normalization']};a,clean,Y,o,bank=data(q['dataset'],q['seed']);model=Forecast(q['backbone'],Y.shape[-1],q['normalization'],a['scale_floor']).to(DEVICE);assert sha(f.parent/'best.pt')==q['checkpoint_SHA256'];model.load_state_dict(torch.load(f.parent/'best.pt',map_location=DEVICE,weights_only=True)['model']);model.eval();mu0,s0=model_statistics(model,clean,np.ones_like(clean,bool),DEVICE);u=R/'raw'/q['dataset']/q['backbone']/str(q['seed'])/q['normalization'];u.mkdir(parents=True,exist_ok=True)
  for meta,x,mask in bank:cell(model,core,meta,x,mask,clean,Y,o,mu0,s0,u)
  save(R/'rows.json',rows);save(R/'structure_rows.json',structure);print('CHECKPOINT_DONE',core,len(rows),round(time.perf_counter()-START,1),flush=True);del model;gc.collect();torch.cuda.empty_cache()
except TimeoutError as e:save(R/'stopped.json',{'reason':str(e),'completed_cells':len(rows)})
save(R/'rows.json',rows);save(R/'structure_rows.json',structure);save(R/'budget.json',{'diagnostic_wall_s':prior_wall+time.perf_counter()-START,'prior_failed_attempt_conservative_s':prior_wall,'new_fits':0,'new_training_wall_s':0,'complete_cells':len(rows),'planned_cells':1440,'all48_checkpoints':len(paths),'includes_GPU_inference_and_compression_IO':True});print('DIAGNOSTICS_FINISHED',len(rows),flush=True)
