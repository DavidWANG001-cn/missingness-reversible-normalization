from core25 import *
START=time.perf_counter();records=[];featurenames=['n_obs','mu_obs','sd_obs','mu_train','sd_train','longest_missing_run','trailing_missing_run','observed_time_span','coverage_q1','coverage_q2','coverage_q3','coverage_q4'];raw={}
for ds in ['ETTh1','Weather']:
 a=np.load(OLD/'data'/ds/'prepared.npz');z=a['scaled'];end=next(q['boundaries'][0] for q in load(OLD/'data_manifest.json') if q['dataset']==ds);tm=np.nanmean(z[:end],0);ts=np.nanstd(z[:end],0)
 for role,nwin in [('train',64),('validation',32)]:
  o=a[role+'_origins'][:nwin];xx=np.stack([z[t-96:t] for t in o]);fullmu=xx.mean(1);fullsd=np.sqrt(xx.var(1)+1e-5);bycond={c:[] for c in CONDS[1:]}
  for rep in range(12):
   mm=masks(xx.shape,251000+rep+int(role=='validation')*1000)
   for cond in CONDS[1:]:
    if cond in ['early','middle','late'] and rep>0:continue
    m=mm[cond];n=m.sum(1);mu=np.where(m,xx,0).sum(1)/n;sd=np.sqrt(np.where(m,(xx-mu[:,None,:])**2,0).sum(1)/n+1e-5);bycond[cond].append((mu,sd));idx=np.where(m,np.arange(96)[None,:,None],-1);last=idx.max(1);first=np.where(m,np.arange(96)[None,:,None],96).min(1);long=np.zeros_like(n)
    for t in range(96):
     if t==0:run=np.zeros_like(n)
     run=np.where(m[:,t],0,run+1);long=np.maximum(long,run)
    cov=np.stack([m[:,j:j+24].mean(1) for j in [0,24,48,72]],-1);features=np.stack([n,mu,sd,np.broadcast_to(tm,n.shape),np.broadcast_to(ts,n.shape),long,95-last,last-first+1,*[cov[:,:,j] for j in range(4)]],-1)
    for i,origin in enumerate(o):
     for c in range(xx.shape[2]):records.append({'dataset':ds,'role':role,'origin':int(origin),'channel':c,'condition':cond,'replicate':rep,**dict(zip(featurenames,features[i,c].tolist())),'mu_error':float(mu[i,c]-fullmu[i,c]),'scale_error':float(sd[i,c]-fullsd[i,c]),'target_mu_squared_error':float((mu[i,c]-fullmu[i,c])**2),'target_scale_squared_error':float((sd[i,c]-fullsd[i,c])**2)})
    raw[f'{ds}_{role}_{cond}_{rep}_mask']=m
  for cond,values in bycond.items():
   mus=np.stack([v[0] for v in values]);sds=np.stack([v[1] for v in values]);raw[f'{ds}_{role}_{cond}_mu']=mus;raw[f'{ds}_{role}_{cond}_sd']=sds
np.savez_compressed(R/'reliability_inputs.npz',**raw);save(R/'reliability_records.json',records)
summ=[]
for ds in ['ETTh1','Weather']:
 for role in ['train','validation']:
  for cond in CONDS[1:]:
   mus=raw[f'{ds}_{role}_{cond}_mu'];sds=raw[f'{ds}_{role}_{cond}_sd'];rr=[q for q in records if q['dataset']==ds and q['role']==role and q['condition']==cond];summ.append({'dataset':ds,'role':role,'condition':cond,'replicates':len(mus),'n_obs':67,'mean_estimation_bias':float(np.mean([q['mu_error'] for q in rr])),'mean_squared_estimation_error':float(np.mean([q['target_mu_squared_error'] for q in rr])),'scale_squared_estimation_error':float(np.mean([q['target_scale_squared_error'] for q in rr])),'within_window_mu_variance':float(mus.var(0,ddof=1).mean()) if len(mus)>1 else None,'within_window_scale_variance':float(sds.var(0,ddof=1).mean()) if len(mus)>1 else None,'fixed_position_variance_not_defined':len(mus)==1})
scores=[];pred={};coeff=[]
for ds in ['ETTh1','Weather']:
 tr=[q for q in records if q['dataset']==ds and q['role']=='train'];va=[q for q in records if q['dataset']==ds and q['role']=='validation'];y0=np.array([[q['target_mu_squared_error'],q['target_scale_squared_error']] for q in tr]);y1=np.array([[q['target_mu_squared_error'],q['target_scale_squared_error']] for q in va])
 for model,d in [('R0',1),('R1',5),('R2',12)]:
  x0=np.array([[q[k] for k in featurenames[:d]] for q in tr]);x1=np.array([[q[k] for k in featurenames[:d]] for q in va]);mean=x0.mean(0);sd=x0.std(0);sd=np.where(sd>1e-12,sd,1);xx=np.c_[np.ones(len(x0)),(x0-mean)/sd];vv=np.c_[np.ones(len(x1)),(x1-mean)/sd];pen=np.eye(d+1);pen[0,0]=0;w=np.linalg.solve(xx.T@xx+pen,xx.T@y0);pp=vv@w;pred[f'{ds}_{model}_prediction']=pp;coeff.append({'dataset':ds,'model':model,'features':featurenames[:d],'train_feature_mean':mean,'train_feature_sd':sd,'coefficients':w,'alpha':1.,'train_records':len(tr),'validation_records':len(va),'hidden_values_in_features':False})
  for cond in ['all']+CONDS[1:]:
   select=np.ones(len(va),bool) if cond=='all' else np.array([q['condition']==cond for q in va]);err=np.mean((y1[select]-pp[select])**2,0);scores.append({'dataset':ds,'regression':model,'condition':cond,'target_mu_error_prediction_MSE':float(err[0]),'target_scale_error_prediction_MSE':float(err[1]),'records':int(select.sum()),'metric_note':'MSE of predicted SQUARED statistic estimation errors; not forecasting MSE'})
 pred[f'{ds}_validation_truth']=y1
np.savez_compressed(R/'coverage_regression_predictions.npz',**pred);save(R/'coverage_regression_coefficients.json',coeff);save(R/'coverage_scores.json',scores);save(R/'reliability_summary.json',summ);b=load(R/'budget.json');b['CPU_diagnostic_wall_s']+=time.perf_counter()-START;save(R/'budget.json',b);print('RELIABILITY_DONE',len(records),len(scores))
