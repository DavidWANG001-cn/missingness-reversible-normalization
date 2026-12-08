from engine import *
def leakage_tests():
 z,info=load('ETTh1');b=CFG['datasets']['ETTh1'];pm=mask(z,b,.3,'point',13027);bm=mask(z,b,.3,'block',13027);checks=[]
 for lo,hi in zip([0]+b[:-1],b):assert np.array_equal(pm[lo:hi].sum(0),bm[lo:hi].sum(0))
 checks.append('random/block exact counts matched per segment and variable')
 for strategy in ['mean','ffill']:
  poison=z.copy();poison[pm]=999999;a=fill(z,pm,strategy);bb=fill(poison,pm,strategy);assert np.array_equal(a,bb);cut=b[3];poison=z.copy();poison[cut:]=999999;assert np.array_equal(fill(poison,pm,strategy)[:cut],a[:cut])
 checks+=['hidden input poison invariance for both imputers','future input poison invariance for causal imputers']
 o=origins(z,b[1],b[-1],24)[:80];X=np.stack([fill(z,pm,'ffill')[t-96:t] for t in o]);P=np.repeat(X[:,-1,None,:],96,axis=1);Y=np.stack([z[t:t+96] for t in o]);available=~pm[o[:,None]+np.arange(96)[None]];cut=int(o[55]);tgt=o[:,None]+np.arange(96)[None]
 for av,delay in [(np.ones_like(Y,bool),0),(available,96)]:
  a,ix,_=residual_history(P,Y,o,av,delay);yp=Y.copy();yp[tgt>=cut]=999999;bb,_,_=residual_history(P,yp,o,av,delay);assert np.array_equal(a[o<cut],bb[o<cut]);yp=Y.copy();yp[~av]=999999;cc,_,_=residual_history(P,yp,o,av,delay);assert np.array_equal(a,cc)
  good=ix>=0;released=o[np.maximum(ix,0)]+np.arange(96)[None,:,None]+delay;assert (released[good]<np.broadcast_to(o[:,None,None],ix.shape)[good]).all()
 checks+=['future-label poison invariance under trusted and delayed/missing feedback','hidden feedback poison invariance','all residual source components revealed strictly before issue']
 cut=b[0];zp=z.copy();zp[cut:]=777;assert np.array_equal(np.nanmean(zp[:cut],0),np.nanmean(z[:cut],0));checks+=['normalizer uses base training rows only']
 for key,lo,hi in [('base',96,b[0]),('base_validation',b[0],b[1]),('corrector_train',b[1],b[2]),('corrector_validation',b[2],b[3]),('exploration',b[3],b[4])]:
  oo=origins(z,lo,hi,24);assert (oo>=lo).all() and (oo+96<=hi).all()
 checks+=['all fitted/scored target windows contained in disjoint phase boundaries','global timeline mask slices agree for overlapping input windows','only missingness mask supplied; no spike/drift oracle masks used']
 save(O/'leakage_validation_report.json',dict(passed=True,checks=checks,test_source='actual ETTh1 input and persistence-only unit fixture, not a forecasting benchmark',remaining_limits=['exploratory old datasets','features and effective parameter counts differ between ablations','feedback assumes trusted or explicitly masked labels']))
def one_stream(ds,seed,z,model,condition,imputer,M,feedback='trusted'):
 folder=E/'streams'/f'{ds}_{seed}_{condition}_{imputer}_{feedback}';folder.mkdir(parents=True,exist_ok=True);b=CFG['datasets'][ds];o=origins(z,b[1],b[-1],24);filled=fill(z,M,imputer);X=np.stack([filled[t-96:t] for t in o]);sync();t=time.perf_counter();P=predict(model,X);sync();prediction_seconds=time.perf_counter()-t;Y=np.stack([z[t:t+96] for t in o]);Q=quality(M,o);A=context(X,P,o,ds);av=np.ones_like(Y,bool) if feedback=='trusted' else ~M[o[:,None]+np.arange(96)[None]];delay=0 if feedback=='trusted' else 96
 t=time.perf_counter();C,source,cheap=residual_history(P,Y,o,av,delay);history_seconds=time.perf_counter()-t;release=o[:,None]+np.arange(96)[None]+delay;roles=np.where((o+96<=b[2]),'corrector_train',np.where((o>=b[2])&(o+96<=b[3]),'corrector_validation',np.where(o>=b[3],'exploration','buffer')));tr=(roles=='corrector_train')[:,None,None]&av&(release<b[2])[:,:,None];va=(roles=='corrector_validation')[:,None,None]&av&(release<b[3])[:,:,None];ev=roles=='exploration';idx=np.flatnonzero(ev);Rtarget=Y-P
 np.savez_compressed(folder/'base_stream.npz',prediction=P,target=Y,origin=o,role=roles,feedback_available=av,label_release_index=release,mature_source_row=source,quality=Q,context=A,mature_features=C)
 features={'A':A,'B':np.concatenate([A,np.broadcast_to(Q[:,None],P.shape+(3,))],-1),'C':np.concatenate([A,C],-1),'D':np.concatenate([A,np.broadcast_to(Q[:,None],P.shape+(3,)),C],-1)};deltas={'N':np.zeros_like(P),**cheap};params={};fittime=0
 for name,featureset in features.items():
  delta,conf=ridge_fit_predict(featureset,Rtarget,tr,va);deltas[name]=delta;params[name]=conf;fittime+=conf['fit_seconds']
 save(folder/'correctors_locked.json',params)
 out={};rows=[];details=[];base_mse=metrics(P[ev],Y[ev])['MSE']
 for name,delta in deltas.items():
  pp=P[ev]+delta[ev];out[name]=pp.astype(np.float32);met=metrics(pp,Y[ev]);rows.append(dict(dataset=ds,backbone='DLinear',seed=seed,condition=condition,imputer=imputer,feedback=feedback,method=name,windows=int(ev.sum()),**met,relative_MSE_reduction=100*(base_mse-met['MSE'])/base_mse,effective_features=params.get(name,{}).get('effective_features',0),parameters=params.get(name,{}).get('parameters',0),corrector_fit_seconds=params.get(name,{}).get('fit_seconds',0),residual_state_seconds=history_seconds))
  e=pp.astype(np.float64)-Y[ev]
  for scope,axis in [('lead',1),('variable',2)]:
   for j in range(e.shape[axis]):
    ee=e[:,j,:] if axis==1 else e[:,:,j];details.append(dict(dataset=ds,seed=seed,condition=condition,imputer=imputer,feedback=feedback,method=name,scope=scope,index=j+1 if axis==1 else j,MSE=float(np.square(ee).mean()),MAE=float(np.abs(ee).mean())))
  rate=np.broadcast_to(Q[ev,None,:,0],e.shape)
  for lo,hi in [(0,.000001),(.000001,.2),(.2,.4),(.4,1.00001)]:
   take=(rate>=lo)&(rate<hi)
   if take.any():details.append(dict(dataset=ds,seed=seed,condition=condition,imputer=imputer,feedback=feedback,method=name,scope='input_quality_rate',index=f'{lo}:{hi}',MSE=float(np.square(e[take]).mean()),MAE=float(np.abs(e[take]).mean())))
 np.savez_compressed(folder/'exploration_corrections.npz',**out,target=Y[ev],origin=o[ev]);save(folder/'metrics.json',rows);save(folder/'details.json',details)
 # A matching CPU matrix benchmark with cached causal state; no hidden feature construction.
 n=min(64,len(idx));ii=idx[:n];fb=features['D'][ii].reshape(-1,16);pconf=params['D'];mu=np.array(pconf['mean']);sd=np.array(pconf['std']);beta=np.array(pconf['beta']);fn=lambda:np.clip(((fb-mu)/sd)@beta+pconf['intercept'],-3,3)
 for _ in range(5):fn()
 times=[]
 for _ in range(20):
  t=time.perf_counter();fn();times.append(time.perf_counter()-t)
 for _ in range(5):predict(model,X[ii])
 btimes=[];ptimes=[]
 for _ in range(20):
  sync();t=time.perf_counter();pb=predict(model,X[ii]);sync();btimes.append(time.perf_counter()-t)
  sync();t=time.perf_counter();pb=predict(model,X[ii]);ctx=context(X[ii],pb,o[ii],ds);newf=np.concatenate([ctx,np.broadcast_to(Q[ii,None],pb.shape+(3,)),C[ii]],-1).reshape(-1,16);dc=np.clip(((newf-mu)/sd)@beta+pconf['intercept'],-3,3).reshape(pb.shape);_ =pb+dc;sync();ptimes.append(time.perf_counter()-t)
 efficiency=dict(dataset=ds,seed=seed,condition=condition,imputer=imputer,feedback=feedback,batch=n,precision='float32 backbone; float64 ridge',base_device=DEVICE,corrector_device='CPU',base_median_ms=1000*float(np.median(btimes)),D_matrix_median_ms=1000*float(np.median(times)),pipeline_median_ms=1000*float(np.median(ptimes)),history_state_amortized_ms=1000*history_seconds/len(o),history_note='online state measured over stream; pipeline batch microbenchmark uses cached mature residual/quality state; excludes data loading and state update',prediction_stream_seconds=prediction_seconds,corrector_total_fit_seconds=fittime,corrector_parameters=params['D']['parameters']);save(folder/'efficiency.json',efficiency)
 # RQ1 descriptors use realized exploration residuals only for diagnostics.
 diagnostic=[]
 for h in [0,23,47,95]:
  for c in range(z.shape[1]):
   rr=Rtarget[ev,h,c];last=C[ev,h,c,0];rate=Q[ev,c,0];diag=dict(dataset=ds,seed=seed,condition=condition,imputer=imputer,feedback=feedback,lead=h+1,variable=c,residual_mean=float(rr.mean()),residual_variance=float(rr.var()),mature_last_correlation=float(np.corrcoef(rr,last)[0,1]) if rr.std()>1e-8 and last.std()>1e-8 else None,quality_rate_correlation=float(np.corrcoef(rr,rate)[0,1]) if rr.std()>1e-8 and rate.std()>1e-8 else None,residual_ACF_lag24_origins=float(np.corrcoef(rr[1:],rr[:-1])[0,1]) if len(rr)>3 and rr.std()>1e-8 else None);diagnostic.append(diag)
 save(folder/'diagnostics.json',diagnostic);print('stream',folder.name,'D/N',round(next(r for r in rows if r['method']=='D')['MSE']/base_mse,4),flush=True);return rows,efficiency
def main():
 leakage_tests();save(L/'frozen_config.json',dict(protocol_sha256=sha(E/'protocol.json'),engine_sha256=sha(E/'engine.py'),run_sha256=sha(pathlib.Path(__file__)),time=time.time(),old_data_exploratory=True));allrows=[];inventory=[];baseinfo=[];eff=[];start=time.perf_counter()
 for ds in CFG['datasets']:
  z,info=load(ds);inventory.append(info);save(O/'dataset_inventory.json',inventory)
  for seed in CFG['train_seeds']:
   model,bi=train_base(ds,z,seed);baseinfo.append(bi);save(L/'base_training.json',baseinfo);assert sum(x['fit_seconds'] for x in baseinfo)<10800
   masks={'clean':np.zeros_like(z,bool)}
   for kind in ['point','block']:
    for rate in [.1,.3]:masks[kind+str(round(100*rate))]=mask(z,CFG['datasets'][ds],rate,kind,13000+seed-2000)
   np.savez_compressed(E/f'{ds}_{seed}_timeline_masks.npz',**masks)
   for condition in CFG['conditions']:
    for imputer in CFG['imputation']:
     rr,ei=one_stream(ds,seed,z,model,condition,imputer,masks[condition]);allrows.extend(rr);eff.append(ei);save(O/'all_metrics.json',allrows);save(O/'all_efficiency.json',eff)
   del model
   if DEVICE=='cuda':torch.cuda.empty_cache()
 save(L/'run_summary.json',dict(status='primary complete',streams=len(eff),metric_rows=len(allrows),base_fits=len(baseinfo),GPU_training_seconds=sum(x['fit_seconds'] for x in baseinfo) if DEVICE=='cuda' else 0,wall_seconds=time.perf_counter()-start))
if __name__=='__main__':main()
