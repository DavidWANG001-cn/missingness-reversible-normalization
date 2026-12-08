from core25 import *
import gc
START=time.perf_counter();assert load(R/'training_complete.json')['fits']==60
rows=[];CACHE={};trajectory=[]
@torch.inference_mode()
def qforward(model,x,mu,sd):
 out=[]
 for j in range(0,len(x),128):
  z=(torch.as_tensor(x[j:j+128],device=DEVICE)-torch.as_tensor(mu[j:j+128],device=DEVICE))/torch.as_tensor(sd[j:j+128],device=DEVICE);q=model.base(z) if model.kind=='DLinear' else model.base(z.transpose(1,2)).transpose(1,2);out.append(q.cpu().numpy())
 return np.concatenate(out)
def boot(v):
 n=len(v);rng=np.random.default_rng(250025);ix=(rng.integers(n-7,size=(200,int(np.ceil(n/8)),1))+np.arange(8)[None,None,:]).reshape(200,-1)[:,:n];return np.quantile(v[ix].mean(1),[.025,.975])
for f in sorted((R/'runs').glob('*/*/*/*/result.json')):
 result=load(f);ds=result['dataset'];bone=result['backbone'];seed=result['seed'];method=result['method'];key=(ds,seed)
 if key not in CACHE:CACHE[key]=data(ds,seed,True)
 a,bank,mu,second=CACHE[key];v=bank['exploration'];xclean=v['clean'];Y=v['targets'].astype(np.float64);model=Model(bone,len(mu),method,a['scale_floor'],mu,second,result['kappa'] or 0).to(DEVICE);assert sha(f.parent/'best.pt')==result['checkpoint_SHA256'];model.load_state_dict(torch.load(f.parent/'best.pt',map_location=DEVICE,weights_only=True)['model']);model.eval();m0,s0=model_statistics(model,xclean,np.ones_like(xclean,bool),DEVICE)
 core={k:result[k] for k in ['dataset','backbone','seed','method']};preds={'origins':v['origins'],'y_true':v['targets']}
 for e in load(f.parent/'epochs.json'):trajectory.append(core|e)
 for k,cond in enumerate(CONDS):
  if load(R/'budget.json')['CPU_diagnostic_wall_s']+time.perf_counter()-START>3500:raise RuntimeError('Diagnostic budget guard')
  x=v[f'x{k}'];mask=v[f'm{k}'];m1,s1=model_statistics(model,x,mask,DEVICE);t=time.perf_counter();q0=qforward(model,x,m0,s0);q1=qforward(model,x,m1,s1);p00=q0*s0+m0;p11=q1*s1+m1;p10=predict(model,x,mask,DEVICE,stats=(m1,s0));p01=predict(model,x,mask,DEVICE,stats=(m0,s1));seconds=time.perf_counter()-t
  # Mean/scaleinterventions use matched input and inverse statistics, all oracle-containing paths OFFLINE.
  q0d=q0.astype(np.float64);q1d=q1.astype(np.float64);s0d=s0.astype(np.float64);s1d=s1.astype(np.float64);m0d=m0.astype(np.float64);m1d=m1.astype(np.float64);A=s0d*(q1d-q0d);B=(s1d-s0d)*q0d+m1d-m0d;C=(s1d-s0d)*(q1d-q0d);dp=(s1d*q1d+m1d)-(s0d*q0d+m0d);dual=float(np.max(abs(dp-A-B-C)));assert dual<1e-9
  pernorm=np.stack([np.linalg.norm(t,axis=1) for t in [A,B,C,dp]],-1);den=pernorm[:,:,:3].sum(-1);cancel=1-np.divide(pernorm[:,:,3],den,out=np.full_like(den,np.nan),where=den!=0);delta=p11.astype(np.float64)-p00.astype(np.float64);e0=Y-p00;loss00=e0**2;loss11=(Y-p11)**2;extra=loss11-loss00;assert np.max(abs(extra-delta**2+2*e0*delta))<1e-9
  mean_loss=(Y-p10)**2-loss00;scale_loss=(Y-p01)**2-loss00;interaction=extra-mean_loss-scale_loss;pv=extra.mean((1,2));ci=boot(pv);obsrep=np.where(mask,(x-m1)/s1-(x-m0)/s0,np.nan)
  row=core|{'condition':cond,'MSE':float(loss11.mean()),'MAE':float(np.mean(abs(Y-p11))),'oracle_reference_MSE_OFFLINE':float(loss00.mean()),'statistic_extra_MSE':float(extra.mean()),'relative_statistic_extra_MSE':float(extra.mean()/loss00.mean()),'statistic_extra_CI_low':float(ci[0]),'statistic_extra_CI_high':float(ci[1]),'mean_only_extra_MSE_OFFLINE':float(mean_loss.mean()),'scale_only_extra_MSE_OFFLINE':float(scale_loss.mean()),'location_scale_interaction_MSE_OFFLINE':float(interaction.mean()),'mean_component_RMSE_OFFLINE':float(np.sqrt(np.mean((p10-p00)**2))),'scale_component_RMSE_OFFLINE':float(np.sqrt(np.mean((p01-p00)**2))),'mean_statistic_shift_MAE':float(abs(m1-m0).mean()),'scale_statistic_shift_MAE':float(abs(s1-s0).mean()),'observed_representation_RMSE':float(np.sqrt(np.nanmean(obsrep.astype(np.float64)**2))),'q_displacement_RMSE':float(np.sqrt(np.mean((q1d-q0d)**2))),'prediction_displacement_RMSE':float(np.sqrt(np.mean(delta**2))),'A_L2':float(pernorm[:,:,0].mean()),'B_L2':float(pernorm[:,:,1].mean()),'C_L2':float(pernorm[:,:,2].mean()),'net_L2':float(pernorm[:,:,3].mean()),'cancellation_defined_mean':float(np.nanmean(cancel)) if np.isfinite(cancel).any() else None,'cancellation_undefined_count':int(np.isnan(cancel).sum()),'harm_fraction':float(np.mean(extra>0)),'dual_max_abs':dual,'inference_4paths_wall_s':seconds,'n_obs':int(mask.sum(1).min()),'kappa':result['kappa']}
  rows.append(row);preds[f'prediction_{k}']=p11;preds[f'actual_mu_{k}']=m1;preds[f'actual_scale_{k}']=s1
  np.savez_compressed(f.parent/(cond+'_decomposition.npz'),origins=v['origins'],q0_OFFLINE=q0,q1=q1,mu_reference_OFFLINE=m0,scale_reference_OFFLINE=s0,mu_actual=m1,scale_actual=s1,p_reference_OFFLINE=p00,p_mean_only_OFFLINE=p10,p_scale_only_OFFLINE=p01,p_actual=p11,per_origin_statistic_extra_MSE=pv,per_origin_MSE=loss11.mean((1,2)),per_lead_MSE=loss11.mean((0,2)),per_channel_MSE=loss11.mean((0,1)),per_channel_original_MSE=loss11.mean((0,1))*a['std']**2,mean_only_loss=mean_loss,scale_only_loss=scale_loss,location_scale_interaction_loss=interaction,unit_path_norms=pernorm,cancellation=cancel)
 np.savez_compressed(f.parent/'predictions.npz',**preds);save(f.parent/'forecast_results.json',rows[-6:]);save(R/'forecast_rows.json',rows);print('DIAG',ds,bone,seed,method,len(rows),round(time.perf_counter()-START,1),flush=True);del model;gc.collect();torch.cuda.empty_cache()
save(R/'trajectory_rows.json',trajectory);b=load(R/'budget.json');b['CPU_diagnostic_wall_s']+=time.perf_counter()-START;save(R/'budget.json',b);save(R/'diagnostic_complete.json',{'cells':len(rows),'wall_s':time.perf_counter()-START,'new_fits':0});print('ALL360_DIAGNOSTICS_DONE')
