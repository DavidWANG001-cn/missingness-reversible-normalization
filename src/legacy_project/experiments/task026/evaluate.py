from core26 import *
import gc
START=time.perf_counter();selection=load(R/'selection_frozen.json');selection_sha=sha(R/'selection_frozen.json');rows=[];summaries=[];comparisons=[];cache={}
@torch.inference_mode()
def qforward(model,x,mu,sd):
 out=[]
 for j in range(0,len(x),128):
  z=(torch.as_tensor(x[j:j+128],device=DEVICE)-torch.as_tensor(mu[j:j+128],device=DEVICE))/torch.as_tensor(sd[j:j+128],device=DEVICE);q=model.base(z) if model.kind=='DLinear' else model.base(z.transpose(1,2)).transpose(1,2);out.append(q.cpu().numpy())
 return np.concatenate(out)
def boot(delta,base):
 n=len(delta);rng=np.random.default_rng(260026);ix=(rng.integers(n-7,size=(200,int(np.ceil(n/8)),1))+np.arange(8)[None,None,:]).reshape(200,-1)[:,:n];return np.quantile(delta[ix].mean(1),[.025,.975]),np.quantile(delta[ix].mean(1)/base[ix].mean(1),[.025,.975])
oldrows=load(PREV/'forecast_rows.json')
for s in selection['selection']:
 ds=s['dataset'];bone=s['backbone'];kap=s['chosen_kappa']
 for seed in [2301,2302,2303]:
  if (ds,seed) not in cache:cache[(ds,seed)]=data(ds,seed,'exploration')
  a,v,mu,second=cache[(ds,seed)];Y=v['targets'].astype(np.float64);clean=v['clean'];rawmu=clean.mean(1,keepdims=True);rawsd=np.sqrt(clean.var(1,keepdims=True)+1e-5);u=R/'selected'/ds/bone/str(seed);u.mkdir(parents=True,exist_ok=True);payload={'origins':v['origins'],'y_true':v['targets']};core={'dataset':ds,'backbone':bone,'seed':seed,'method':'M4_prediction_selected','kappa':kap}
  if kap:
   f=R/'runs'/ds/bone/str(seed)/str(kap)/'result.json';r=load(f);assert sha(f.parent/'best.pt')==r['checkpoint_SHA256'];model=Model(bone,len(mu),'M4',a['scale_floor'],mu,second,kap).to(DEVICE);model.load_state_dict(torch.load(f.parent/'best.pt',map_location=DEVICE,weights_only=True)['model']);model.eval();m0,s0=model_statistics(model,clean,np.ones_like(clean,bool),DEVICE)
  for k,cond in enumerate(CONDS):
   if load(R/'budget.json')['CPU_diagnostic_wall_s']+time.perf_counter()-START>3500:raise RuntimeError('mechanismbudget')
   if kap==0:
    old=next(q for q in oldrows if q['dataset']==ds and q['backbone']==bone and q['seed']==seed and q['method']=='M4' and q['condition']==cond);raw=np.load(PREV/'runs'/ds/bone/str(seed)/'M4'/(cond+'_decomposition.npz'));p11=raw['p_actual'];m1=raw['mu_actual'];s1=raw['scale_actual'];row=old|core|{'reused_Task025_kappa0':True,'raw_asset':str((PREV/'runs'/ds/bone/str(seed)/'M4'/(cond+'_decomposition.npz')).relative_to(P))}
   else:
    x=v[f'x{k}'];mask=v[f'm{k}'];m1,s1=model_statistics(model,x,mask,DEVICE);q0=qforward(model,x,m0,s0);q1=qforward(model,x,m1,s1);p00=q0*s0+m0;p11=q1*s1+m1;pm=predict(model,x,mask,DEVICE,stats=(m1,s0));ps=predict(model,x,mask,DEVICE,stats=(m0,s1));q0d=q0.astype(np.float64);q1d=q1.astype(np.float64);a0=m0.astype(np.float64);a1=m1.astype(np.float64);b0=s0.astype(np.float64);b1=s1.astype(np.float64);A=b0*(q1d-q0d);B=(b1-b0)*q0d+a1-a0;C=(b1-b0)*(q1d-q0d);dp=b1*q1d+a1-b0*q0d-a0;er=float(np.max(abs(dp-A-B-C)));assert er<1e-9;norms=np.stack([np.linalg.norm(t,axis=1) for t in [A,B,C,dp]],-1);den=norms[:,:,:3].sum(-1);cancel=1-np.divide(norms[:,:,3],den,out=np.full_like(den,np.nan),where=den!=0);loss0=(Y-p00)**2;loss1=(Y-p11)**2;extra=loss1-loss0;lm=(Y-pm)**2-loss0;ls=(Y-ps)**2-loss0;interaction=extra-lm-ls;ci,rci=boot(extra.mean((1,2)),loss0.mean((1,2)))
    row=core|{'condition':cond,'MSE':float(loss1.mean()),'MAE':float(np.mean(abs(Y-p11))),'oracle_reference_MSE_OFFLINE':float(loss0.mean()),'statistic_extra_MSE':float(extra.mean()),'relative_statistic_extra_MSE':float(extra.mean()/loss0.mean()),'statistic_extra_CI_low':float(ci[0]),'statistic_extra_CI_high':float(ci[1]),'mean_only_extra_MSE_OFFLINE':float(lm.mean()),'scale_only_extra_MSE_OFFLINE':float(ls.mean()),'location_scale_interaction_MSE_OFFLINE':float(interaction.mean()),'dual_max_abs':er,'cancellation_defined_mean':float(np.nanmean(cancel)) if np.isfinite(cancel).any() else None,'cancellation_undefined_count':int(np.isnan(cancel).sum()),'reused_Task025_kappa0':False,'raw_asset':str((u/(cond+'_decomposition.npz')).relative_to(P))}
    np.savez_compressed(u/(cond+'_decomposition.npz'),origins=v['origins'],q0_OFFLINE=q0,q1=q1,mu_reference_OFFLINE=m0,scale_reference_OFFLINE=s0,mu_actual=m1,scale_actual=s1,p_reference_OFFLINE=p00,p_mean_only_OFFLINE=pm,p_scale_only_OFFLINE=ps,p_actual=p11,mean_only_loss=lm,scale_only_loss=ls,location_scale_interaction_loss=interaction,unit_path_norms=norms,cancellation=cancel,per_origin_MSE=loss1.mean((1,2)),per_lead_MSE=loss1.mean((0,2)),per_channel_original_MSE=loss1.mean((0,1))*a['std']**2)
   row['mu_estimation_MSE_complete_raw_OFFLINE']=float(np.mean((m1-rawmu)**2));row['scale_estimation_MSE_complete_raw_OFFLINE']=float(np.mean((s1-rawsd)**2));row['selection_SHA256']=selection_sha;rows.append(row);payload[f'prediction_{k}']=p11;payload[f'mu_{k}']=m1;payload[f'scale_{k}']=s1
   for baseline in ['M0','M1','M2','M3','M4']:
    old=next(q for q in oldrows if q['dataset']==ds and q['backbone']==bone and q['seed']==seed and q['method']==baseline and q['condition']==cond);po=np.load(PREV/'runs'/ds/bone/str(seed)/baseline/'predictions.npz')[f'prediction_{k}'];base=(Y-po)**2;difference=((Y-p11)**2-base).mean((1,2));aci,rci=boot(difference,base.mean((1,2)));comparisons.append(core|{'condition':cond,'baseline':baseline,'baseline_MSE':old['MSE'],'selected_MSE':row['MSE'],'selected_minus_baseline_MSE':float(difference.mean()),'relative_MSE_improvement':float(-difference.mean()/base.mean()),'difference_CI_low':float(aci[0]),'difference_CI_high':float(aci[1]),'relative_difference_CI_low':float(rci[0]),'relative_difference_CI_high':float(rci[1]),'deployable_comparison_no_oracle':True})
  np.savez_compressed(u/'predictions.npz',**payload);sub=rows[-6:];summaries.append(core|{'six_condition_MSE':float(np.mean([r['MSE'] for r in sub])),'five_missing_MSE':float(np.mean([r['MSE'] for r in sub[1:]])),'terminal_MSE':sub[-1]['MSE'],'clean_MSE':sub[0]['MSE'],'six_condition_MAE':float(np.mean([r['MAE'] for r in sub])),'five_missing_MAE':float(np.mean([r['MAE'] for r in sub[1:]]))});save(R/'selected_rows.json',rows);print('SELECTED_EVAL',core,flush=True)
  if kap:del model;gc.collect();torch.cuda.empty_cache()
save(R/'selected_summary.json',summaries);save(R/'paired_comparisons.json',comparisons);b=load(R/'budget.json');b['CPU_diagnostic_wall_s']+=time.perf_counter()-START;save(R/'budget.json',b);save(R/'evaluation_complete.json',{'selected_cells':len(rows),'wall_s':time.perf_counter()-START,'unselected_exploration_evaluations':0,'new_fits':0});print('SELECTED72_CELLS_DONE')
