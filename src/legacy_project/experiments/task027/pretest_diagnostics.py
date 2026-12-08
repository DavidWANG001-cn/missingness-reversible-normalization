from core27 import *
T=time.perf_counter();assert not (R/'test_opened.json').exists();risk=[];raw={};rows=[]
for H in [96,192]:
 vals={k:[] for k in [0,8,32,96]}
 for seed in [2301,2302,2303]:
  v=bank(H,seed,'validation');clean=v['clean'];fm=clean.mean(1,keepdims=True);fs=np.sqrt(clean.var(1,keepdims=True)+1e-5)
  for k in vals:
   m=model('DLinear',H,f'M4_{k}')
   for c in range(6):
    mu,sd=model_statistics(m,v[f'x{c}'],v[f'm{c}'],'cuda');vals[k].append(float(np.mean((mu-fm)**2+(sd-fs)**2)))
 costs=[{'kappa':k,'moment_risk':float(np.mean(vv))} for k,vv in vals.items()];risk.append({'H':H,'chosen_kappa':min(costs,key=lambda q:(q['moment_risk'],q['kappa']))['kappa'],'all_candidates':costs})
for role,nwin in [('train',64),('validation',32)]:
 v=bank(96,2301,role);xx=v['clean'][:nwin];fm=xx.mean(1);fs=np.sqrt(xx.var(1)+1e-5);by={c:[] for c in CONDS[1:]}
 for rep in range(12):
  mm=masks(xx.shape,251000+rep+int(role=='validation')*1000)
  for cond in CONDS[1:]:
   if cond in ['early','middle','late'] and rep>0:continue
   m=mm[cond];n=m.sum(1);mu=np.where(m,xx,0).sum(1)/n;sd=np.sqrt(np.where(m,(xx-mu[:,None,:])**2,0).sum(1)/n+1e-5);assert np.all(n==67);by[cond].append((mu,sd));raw[f'{role}_{cond}_{rep}_mask']=m;raw[f'{role}_{cond}_{rep}_mu']=mu;raw[f'{role}_{cond}_{rep}_sd']=sd
 for cond,vv in by.items():
  mu=np.stack([q[0] for q in vv]);sd=np.stack([q[1] for q in vv]);rows.append({'role':role,'condition':cond,'replicates':len(vv),'n_obs':67,'mu_estimation_MSE':float(np.mean((mu-fm)**2)),'scale_estimation_MSE':float(np.mean((sd-fs)**2)),'within_window_mu_variance':float(mu.var(0,ddof=1).mean()) if len(vv)>1 else None,'within_window_scale_variance':float(sd.var(0,ddof=1).mean()) if len(vv)>1 else None})
np.savez_compressed(R/'reliability_arrays.npz',**raw);save(R/'reliability_summary.json',rows);save(R/'moment_selection_frozen.json',{'UTC':stamp(),'selection':risk,'role':'validation historical statistics only, no future targets, no test','no_predictor_regression_fit':True});b=load(R/'budget.json');b['CPU_diagnostic_s']+=time.perf_counter()-T;save(R/'budget.json',b);print('PRETEST_STATISTIC_SELECTION_AND_RELIABILITY',risk,flush=True)
