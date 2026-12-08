import time
PROCESS_START=time.perf_counter()
from core import *
import collections,gc
assert load(R/'training_complete.json')['fits_completed']==48
DEVICE='cuda';CACHE={};forecast=[];decompositions=[];representation=[];stratified=[];trajectories=[];validation=[];bootstrap_cache={}
def evaldata(ds,seed):
 key=(ds,seed)
 if key in CACHE:return CACHE[key]
 a=np.load(R/'data'/ds/'prepared.npz');z=a['scaled'];o=a['exploration_origins'];m=np.load(R/'data'/ds/f'masks_{seed}.npz');clean=np.stack([z[t-96:t] for t in o]);y=np.stack([z[t:t+96] for t in o]);bank={};cache={'clean_history_OFFLINE_ONLY':clean,'targets':y,'origins':o}
 for k in range(10):
  cond=CONDITIONS[k//2];imp=IMPUTERS[k%2];v,valid=fill_timeline(z,m[cond],imp);xx=np.stack([v[t-96:t] for t in o]);mm=np.stack([valid[t-96:t] for t in o]);bank[k]=(xx,mm);cache[f'filled_{k}']=xx;cache[f'observed_{k}']=mm
 path=R/'data'/ds/f'exploration_inputs_{seed}.npz';np.savez_compressed(path,**cache);CACHE[key]=(a,clean,y,bank);return CACHE[key]
def boot(ds,seed,delta,denom):
 key=(ds,seed,len(delta))
 if key not in bootstrap_cache:
  rng=np.random.default_rng(230023);n=len(delta);starts=rng.integers(0,n-8+1,size=(200,int(np.ceil(n/8))));bootstrap_cache[key]=(starts[:,:,None]+np.arange(8)[None,None,:]).reshape(200,-1)[:,:n]
 ix=bootstrap_cache[key];effects=delta[ix].mean(1);ratios=effects/denom[ix].mean(1);return np.quantile(effects,[.025,.975]),np.quantile(ratios,[.025,.975])
def safe(v):return float(v) if np.isfinite(v) else None
for path in sorted((R/'runs').glob('*/*/*/*/result.json')):
 result=load(path);ds=result['dataset'];kind=result['backbone'];seed=result['seed'];norm=result['normalization'];u=path.parent;a,clean,Y,bank=evaldata(ds,seed);saved=np.load(u/'predictions.npz');assert np.array_equal(saved['y_true'],Y)
 model=Forecast(kind,Y.shape[-1],norm,a['scale_floor']).to(DEVICE);ck=torch.load(u/'best.pt',map_location=DEVICE,weights_only=True);model.load_state_dict(ck['model']);model.eval();assert sha(u/'best.pt')==result['checkpoint_SHA256'];assert sha(u/'predictions.npz')==result['predictions_SHA256'];epochs=load(u/'epochs.json');core={'dataset':ds,'backbone':kind,'seed':seed,'normalization':norm};y64=Y.astype(np.float64)
 for metric in result['metrics']:forecast.append({**core,**metric,'status':'ACTUAL_PAIRED_TRAINING','independent_confirmation':False})
 for e in epochs:trajectories.append({**core,**e})
 mean_clean,scale_clean=model_statistics(model,clean,np.ones_like(clean,dtype=bool),DEVICE);P00=saved['prediction_0'].astype(np.float64);p00_replay=predict(model,clean,np.ones_like(clean,dtype=bool),DEVICE);replayerr=float(np.max(abs(P00-p00_replay)));assert replayerr<1e-5
 w=bias=None
 if kind=='DLinear':
  mat=np.zeros((96,96))
  for i in range(96):
   for offset in range(-12,13):mat[i,np.clip(i+offset,0,95)]+=1/25
  ws=model.base.Linear_Seasonal.weight.detach().cpu().numpy().astype(np.float64);wt=model.base.Linear_Trend.weight.detach().cpu().numpy().astype(np.float64);w=ws@(np.eye(96)-mat)+wt@mat;bias=(model.base.Linear_Seasonal.bias+model.base.Linear_Trend.bias).detach().cpu().numpy().astype(np.float64);np.savez_compressed(u/'affine_operator.npz',W=w,b=bias,row_sum=w.sum(1),moving_average_matrix=mat)
 decomposition_max=loss_max=affine_max=statistics_formula_max=0.
 clean_scale=clean.std(1,dtype=np.float64);cuts=a['strata_cuts'];strata=(clean_scale>cuts[0]).astype(int)+(clean_scale>cuts[1]).astype(int)
 for k in range(10):
  xx,mask=bank[k];P11=saved[f'prediction_{k}'].astype(np.float64);err=(P11-y64);assert abs(np.mean(err**2)-result['metrics'][k]['MSE'])<1e-12
  if k<2:continue
  if load(R/'budget.json')['CPU_math_mechanism_wall_s']+time.perf_counter()-PROCESS_START>5300:raise RuntimeError('CPU diagnostic guard; save partial progress before expansion')
  mu=saved[f'mean_{k}'];scale=saved[f'scale_{k}'];P10=predict(model,xx,mask,DEVICE,stats=(mean_clean,scale_clean)).astype(np.float64);P01=predict(model,clean,mask,DEVICE,stats=(mu,scale)).astype(np.float64);D=P10-P00;S=P01-P00;I=P11-P10-P01+P00;delta=P11-P00;e0=y64-P00;squared=delta**2;interaction=-2*e0*delta;loss_delta=err**2-e0**2;stat_extra=err**2-(y64-P10)**2;eq1=float(np.max(abs(delta-D-S-I)));eq2=float(np.max(abs(loss_delta-squared-interaction)));assert eq1<1e-9 and eq2<1e-9;decomposition_max=max(decomposition_max,eq1);loss_max=max(loss_max,eq2)
  if kind=='DLinear':
   analytic=np.einsum('nlc,hl->nhc',xx.astype(np.float64),w)+scale.astype(np.float64)*bias[None,:,None]+mu.astype(np.float64)*(1-w.sum(1))[None,:,None];ae=float(np.max(abs(analytic-P11)));affine_max=max(affine_max,ae);assert ae<1e-4+1e-5*np.max(abs(P11))
   analyticS=(scale-scale_clean).astype(np.float64)*bias[None,:,None]+(mu-mean_clean).astype(np.float64)*(1-w.sum(1))[None,:,None];se=float(np.max(abs(S-analyticS)));statistics_formula_max=max(statistics_formula_max,se);assert se<1e-4+1e-5*np.max(abs(P01))
  rep=(clean-mu)/scale-(clean-mean_clean)/scale_clean;obs=np.where(mask,rep,np.nan);obs64=obs.astype(np.float64);rep_sq=np.where(mask,rep.astype(np.float64)**2,0);nobs=int(mask.sum());rel=float(stat_extra.mean()/np.mean((y64-P10)**2));per_origin=stat_extra.mean((1,2));base_origin=((y64-P10)**2).mean((1,2));ci,rci=boot(ds,seed,per_origin,base_origin);cond=CONDITIONS[k//2];imp=IMPUTERS[k%2];base={**core,'condition':cond,'imputer':imp}
  drow={**base,'P00_MSE':float(np.mean(e0**2)),'P10_OFFLINE_MSE':float(np.mean((y64-P10)**2)),'P01_OFFLINE_MSE':float(np.mean((y64-P01)**2)),'P11_deployable_MSE':float(np.mean(err**2)),'statistic_path_extra_MSE':float(stat_extra.mean()),'statistic_path_relative_extra_MSE':rel,'statistic_path_MSE_CI_low':float(ci[0]),'statistic_path_MSE_CI_high':float(ci[1]),'statistic_path_relative_CI_low':float(rci[0]),'statistic_path_relative_CI_high':float(rci[1]),'prediction_displacement_RMSE':float(np.sqrt(np.mean(delta**2))),'D_RMSE':float(np.sqrt(np.mean(D**2))),'S_RMSE':float(np.sqrt(np.mean(S**2))),'I_RMSE':float(np.sqrt(np.mean(I**2))),'prediction_displacement_square_mean':float(squared.mean()),'original_error_interaction_mean':float(interaction.mean()),'final_loss_change_mean':float(loss_delta.mean()),'final_loss_harm_fraction':float(np.mean(loss_delta>0)),'final_loss_help_fraction':float(np.mean(loss_delta<0)),'statistic_path_harm_fraction':float(np.mean(stat_extra>0)),'statistic_path_help_fraction':float(np.mean(stat_extra<0)),'origins':len(Y),'forecast_elements':int(Y.size),'offline_interventions_not_ranked':True};decompositions.append(drow)
  representation.append({**base,'observed_representation_RMSE':float(np.sqrt(rep_sq.sum()/nobs)),'observed_representation_max_abs':float(np.nanmax(abs(obs64))),'mean_absolute_mu_shift':float(np.mean(abs(mu-mean_clean))),'mean_absolute_scale_shift':float(np.mean(abs(scale-scale_clean))),'observed_elements':nobs,'prediction_displacement_RMSE':drow['prediction_displacement_RMSE'],'statistic_path_extra_MSE':drow['statistic_path_extra_MSE'],'final_MSE_change':drow['final_loss_change_mean']})
  for group in range(3):
   select=strata==group;nseries=int(select.sum());fullselect=np.broadcast_to(select[:,None,:],Y.shape);historyselect=np.broadcast_to(select[:,None,:],clean.shape);observed_select=historyselect&mask;nn=int(observed_select.sum());sel_delta=stat_extra[fullselect]
   stratified.append({**base,'scale_stratum':['low','middle','high'][group],'stratum_definition':'clean history std compared to training-channel tertiles; offline attribution only','window_channel_pairs':nseries,'target_elements':int(fullselect.sum()),'observed_history_elements':nn,'observed_repr_RMSE':float(np.sqrt(np.sum(rep_sq[observed_select])/nn)) if nn else None,'observed_repr_max_abs':float(np.max(abs(rep[observed_select]))) if nn else None,'statistics_extra_MSE':float(sel_delta.mean()) if len(sel_delta) else None,'deployable_MSE':float(np.mean(err[fullselect]**2)) if fullselect.any() else None,'statistic_harm_fraction':float(np.mean(sel_delta>0)) if len(sel_delta) else None})
  np.savez_compressed(u/f'decomposition_{k}.npz',P00=P00.astype(np.float32),P10_OFFLINE=P10.astype(np.float32),P01_OFFLINE=P01.astype(np.float32),P11=P11.astype(np.float32),D=D,S=S,I=I,delta_prediction=delta,original_error=e0,displacement_square=squared,error_interaction=interaction,loss_change=loss_delta,statistics_extra_loss=stat_extra,observed_representation_delta=obs,observed_mask=mask,mu_clean=mean_clean,sigma_clean=scale_clean,mu_imp=mu,sigma_imp=scale,scale_strata_OFFLINE=strata.astype(np.int8),origins=a['exploration_origins'])
 validation.append({**core,'saved_clean_prediction_replay_max_abs':replayerr,'P_identity_max_abs':decomposition_max,'loss_identity_max_abs':loss_max,'DLinear_affine_forward_max_abs':affine_max if kind=='DLinear' else None,'DLinear_statistics_path_formula_max_abs':statistics_formula_max if kind=='DLinear' else None,'new_fits':0});print('DIAG_DONE',ds,kind,seed,norm,flush=True);del model;gc.collect();torch.cuda.empty_cache()
for name,rows in [('forecast_rows',forecast),('decomposition_rows',decompositions),('representation_rows',representation),('stratified_rows',stratified),('training_trajectory_rows',trajectories),('mechanism_validation',validation)]:save(R/(name+'.json'),rows)
# Same-seed ordinary-control differences, with paired moving-block descriptive intervals.
lookup={(q['dataset'],q['backbone'],q['seed'],q['normalization'],q['condition'],q['imputer']):q for q in forecast};contrasts=[]
for ds in ['ETTh1','Weather']:
 for kind in ['DLinear','PatchTST']:
  for seed in [2301,2302,2303]:
   Y=evaldata(ds,seed)[2].astype(np.float64)
   for before,after in [('N1','N2'),('N2','N3'),('N0','N1')]:
    pp=[np.load(R/'runs'/ds/kind/str(seed)/n/'predictions.npz') for n in [before,after]]
    for k in range(10):
     loss0=(pp[0][f'prediction_{k}'].astype(np.float64)-Y)**2;loss1=(pp[1][f'prediction_{k}'].astype(np.float64)-Y)**2;delta=(loss1-loss0).mean((1,2));base=loss0.mean((1,2));ci,rci=boot(ds,seed,delta,base);contrasts.append({'dataset':ds,'backbone':kind,'seed':seed,'before':before,'after':after,'condition':CONDITIONS[k//2],'imputer':IMPUTERS[k%2],'paired_MSE_after_minus_before':float(delta.mean()),'relative_MSE_after_minus_before':float(delta.mean()/base.mean()),'relative_MSE_improvement_after':float(-delta.mean()/base.mean()),'absolute_CI_low':float(ci[0]),'absolute_CI_high':float(ci[1]),'relative_CI_low':float(rci[0]),'relative_CI_high':float(rci[1]),'uncertainty':'200 moving-block8-origin bootstrap draws, descriptive conditional interval; no IID window significance'})
save(R/'paired_contrast_rows.json',contrasts);elapsed=time.perf_counter()-PROCESS_START;b=load(R/'budget.json');b['CPU_math_mechanism_wall_s']+=elapsed;b['events'].append({'type':'frozen_diagnostic_analysis_full_wall_including_GPU_inference_IO','wall_s':elapsed,'fits':0,'end_utc':stamp()});save(R/'budget.json',b);save(R/'analysis_complete.json',{'wall_s':elapsed,'frozen_checkpoints':len(validation),'decomposition_cells':len(decompositions),'forecast_rows':len(forecast),'fits':0,'all_numerical_checks_passed':True});print('ALL48_CHECKPOINT_DIAGNOSTICS_COMPLETE',elapsed)
