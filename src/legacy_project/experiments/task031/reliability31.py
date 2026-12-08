from core31 import *
assert not (R/'test_opened.json').exists();T=time.perf_counter();rows=[]
for role,nwin in [('train',64),('validation',32)]:
 z=np.load(D/'train_validation_scaled.npy',mmap_mode='r');orig=origin_array(role)[:nwin];xx=np.array(z[orig[:,None]+np.arange(-L,0)]);fm=xx.mean(1);fs=np.sqrt(xx.var(1)+EPS)
 for d in RATES:
  raw={'origins':orig,'full_mu':fm,'full_sd':fs};by={cond:[] for cond in CONDS[1:]}
  for rep in range(12):
   point,block=generate_packed(nwin,d,4100000+d*1000+(100000 if role=='validation' else 0)+rep)
   for cond,packed in [('point',point),('block',block)]:
    mask=np.unpackbits(packed,axis=2).transpose(0,2,1).astype(bool);n=mask.sum(1);mu=np.where(mask,xx,0).sum(1)/n;sd=np.sqrt(np.where(mask,(xx-mu[:,None,:])**2,0).sum(1)/n+EPS);assert np.all(n==96-d);by[cond].append((mu,sd));raw[f'{cond}_{rep}_packed_mask']=packed;raw[f'{cond}_{rep}_mu']=mu;raw[f'{cond}_{rep}_sd']=sd
  for cond,s in [('early',0),('middle',{29:34,48:24,67:14}[d]),('late',96-d)]:
   mask=np.ones_like(xx,dtype=bool);mask[:,s:s+d]=False;n=mask.sum(1);mu=np.where(mask,xx,0).sum(1)/n;sd=np.sqrt(np.where(mask,(xx-mu[:,None,:])**2,0).sum(1)/n+EPS);by[cond]=[(mu,sd)];raw[f'{cond}_mu']=mu;raw[f'{cond}_sd']=sd
  for cond,vals in by.items():
   mu=np.stack([v[0] for v in vals]);sd=np.stack([v[1] for v in vals]);rows.append({'role':role,'deleted_count':d,'condition':cond,'histories':nwin,'channels':C,'replicates':len(vals),'n_observed':96-d,'mu_estimation_MSE':float(np.mean((mu-fm)**2)),'scale_estimation_MSE':float(np.mean((sd-fs)**2)),'within_window_mu_variance':float(np.var(mu,axis=0,ddof=1).mean()) if len(vals)>1 else None,'within_window_scale_variance':float(np.var(sd,axis=0,ddof=1).mean()) if len(vals)>1 else None})
  np.savez_compressed(R/f'reliability_{role}_{d}_PRIVATE.npz',**raw);print('RELIABILITY',role,d,flush=True)
save(R/'reliability_summary.json',{'UTC':stamp(),'rows':rows,'wall_s':time.perf_counter()-T,'test_values_used':False,'model_forward_calls':0});print('RELIABILITY_COMPLETE',len(rows),flush=True)
