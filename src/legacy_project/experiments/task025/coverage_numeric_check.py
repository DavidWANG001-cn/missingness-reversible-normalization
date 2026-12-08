"""Posthoc numerical QA, not new selection: retain registered primary R0/R1/R2.
Check whether standardizing almost-constant global moment features controls gain.
No forecasting model, hyperparameter search or exploratory-target use.
"""
from core25 import *
START=time.perf_counter();rr=load(R/'reliability_records.json');out=[]
names=['n_obs','mu_obs','sd_obs','mu_train','sd_train','longest_missing_run','trailing_missing_run','observed_time_span','coverage_q1','coverage_q2','coverage_q3','coverage_q4']
for ds in ['ETTh1','Weather']:
 tr=[q for q in rr if q['dataset']==ds and q['role']=='train'];va=[q for q in rr if q['dataset']==ds and q['role']=='validation'];y0=np.array([[q['target_mu_squared_error'],q['target_scale_squared_error']] for q in tr]);y1=np.array([[q['target_mu_squared_error'],q['target_scale_squared_error']] for q in va]);scores={}
 for model,d in [('R1',5),('R2',12)]:
  x0=np.array([[q[k] for k in names[:d]] for q in tr]);x1=np.array([[q[k] for k in names[:d]] for q in va]);mean=x0.mean(0);sd=x0.std(0);keep=sd>=1e-4;sd=np.where(keep,sd,1);xx=np.c_[np.ones(len(x0)),np.where(keep,(x0-mean)/sd,0)];vv=np.c_[np.ones(len(x1)),np.where(keep,(x1-mean)/sd,0)];pen=np.eye(d+1);pen[0,0]=0;w=np.linalg.solve(xx.T@xx+pen,xx.T@y0);scores[model]=np.mean((vv@w-y1)**2,0)
 out.append({'dataset':ds,'posthoc_engineering_check':True,'training_only_near_constant_threshold':1e-4,'R1_MSE':scores['R1'],'R2_MSE':scores['R2'],'R2_relative_gain':1-scores['R2']/scores['R1'],'comparison_targets':['squared_mu_estimation_error','squared_scale_estimation_error'],'does_not_replace_registered_primary':True,'no_forecasting_fits':True})
save(R/'coverage_numeric_sensitivity.json',out);b=load(R/'budget.json');b['CPU_diagnostic_wall_s']+=time.perf_counter()-START;b['posthoc_numeric_QA_ridge_fits']=4;save(R/'budget.json',b);print(out)
