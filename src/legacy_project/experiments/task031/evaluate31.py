from core31 import *
import gc
assert (R/'all_training_and_selection_frozen.json').exists();frozen=load(R/'all_training_and_selection_frozen.json')
for name,h in frozen['files'].items():assert sha(P/name)==h,name
for rec in frozen['checkpoints']:assert sha(R/'runs'/str(rec['deleted_count'])/str(rec['seed'])/rec['method']/'best.pt')==rec['checkpoint_SHA256']
T=time.perf_counter();check_budget();selection=load(R/'selection_frozen.json')['selection'];S=R/'scores';S.mkdir(exist_ok=True)
def budget_cell(kind,batches):
 b=load(R/'budget.json');assert b['test_cells']<723;b['test_cells']+=1;b['test_batch_forwards']+=batches;b.setdefault('test_kinds',{});b['test_kinds'][kind]=b['test_kinds'].get(kind,0)+1;save(R/'budget.json',b)
if not (R/'test_opened.json').exists():save(R/'test_opened.json',{'UTC':stamp(),'frozen_manifest_SHA256':sha(R/'all_training_and_selection_frozen.json'),'single_phase':True,'data_prefix_rows_before_open':14035,'role':'test indices14035:17544 only now authorized'})
if not (D/'scaled_full_AFTER_TEST.npy').exists():
 # This is the only numerical test loader. It is unreachable before full freeze.
 prefix=np.load(D/'train_validation_scaled.npy');a=np.load(D/'train_stats.npz');raw=np.empty((3509,C),np.float64)
 with (D/'test_SEALED.txt').open('rb') as f:
  for i in range(3509):raw[i]=[float(v) for v in next(f).strip().split(b',')]
  assert not f.read(1)
 assert np.isfinite(raw).all(),'Nonfinite test data: stop; no posttest row/channel filtering'
 z=((raw-a['raw_mean'])/a['raw_std']).astype(np.float32);np.save(D/'scaled_full_AFTER_TEST.npy',np.concatenate([prefix,z]));save(R/'test_data_open_manifest.json',{'UTC':stamp(),'numerical_test_rows':3509,'training_scaler_SHA256':sha(D/'train_stats.npz'),'full_scaled_shape':[17544,C],'test_data_finite':True,'no_test_fitting':True});del raw,z,prefix
for d in RATES:
 for seed in SEEDS:
  paths=[D/f'masks_test_{seed}_{d}_{k}.npy' for k in ['point','block']]
  if not all(p.exists() for p in paths):
   point,block=generate_packed(len(origin_array('test')),d,seed_for(seed,'test',d));np.save(paths[0],point);np.save(paths[1],block)
targetfile=D/'test_targets_PRIVATE.npy'
if not targetfile.exists():z=np.load(D/'scaled_full_AFTER_TEST.npy',mmap_mode='r');np.save(targetfile,z[origin_array('test')[:,None]+np.arange(H)])
Y=np.load(targetfile,mmap_mode='r')
def labels(sel,method):
 a=[method]
 for name,k in [('M4-Moment',sel['M4_Moment_kappa']),('M4-Forecast',sel['M4_Forecast_kappa'])]:
  if method==f'M4_{k}':a.append(name)
 if method=='M4_0':a.append('M4-kappa0')
 if method==sel['global_selected_method']:a.append('Global-Validation-Selected')
 return '|'.join(a)
def boot(delta,base=None):
 n=len(delta);bl=8;rng=np.random.default_rng(310031);ix=(rng.integers(n-bl+1,size=(200,math.ceil(n/bl),1))+np.arange(bl)[None,None,:]).reshape(200,-1)[:,:n];v=delta[ix].mean(1)
 if base is not None:v=v/base[ix].mean(1)
 return np.quantile(v,[.025,.975])
@torch.inference_mode()
def deployed(m,bank,k,keep_details):
 errors=[];abserrors=[];details={x:[] for x in ['q1','mu1','s1']} if keep_details else {}
 for j in range(0,len(bank.origins),BATCH):
  x,mask,y,_=bank.batch(np.arange(j,min(j+BATCH,len(bank.origins))),k);p,q,mu,sd=m.details(x,mask);assert torch.isfinite(p).all();err=p.double()-y.double();errors.append(err.square().mean((1,2)).cpu().numpy());abserrors.append(err.abs().mean((1,2)).cpu().numpy())
  if keep_details:
   for name,v in [('q1',q),('mu1',mu),('s1',sd)]:details[name].append(v.cpu().numpy())
 return np.concatenate(errors),np.concatenate(abserrors),{name:np.concatenate(x) for name,x in details.items()}
@torch.inference_mode()
def extra_paths(m,bank,actual):
 pieces={k:[] for k in ['q0','mu0','s0','pmean','pscale']}
 for j in range(0,len(bank.origins),BATCH):
  ix=np.arange(j,min(j+BATCH,len(bank.origins)));x,mask,_,clean=bank.batch(ix,5,targets=False);ref=m.statistics(clean,torch.ones_like(mask));mu1=torch.as_tensor(actual['mu1'][j:j+BATCH],device='cuda');s1=torch.as_tensor(actual['s1'][j:j+BATCH],device='cuda');p0,q0,mu0,s0=m.details(x,mask,ref);pm=m.details(x,mask,(mu1,s0))[0];ps=m.details(x,mask,(mu0,s1))[0]
  for name,v in [('q0',q0),('mu0',mu0),('s0',s0),('pmean',pm),('pscale',ps)]:pieces[name].append(v.cpu().numpy())
 return {k:np.concatenate(v) for k,v in pieces.items()}
def mechanism(m,bank,actual,deployed_loss,train_d,eval_d,seed,method,out):
 data=actual|extra_paths(m,bank,actual);data['origins']=bank.origins
 q0=data['q0'].astype(np.float64);q1=data['q1'].astype(np.float64);mu0=data['mu0'].astype(np.float64);mu1=data['mu1'].astype(np.float64);s0=data['s0'].astype(np.float64);s1=data['s1'].astype(np.float64);dm=mu1-mu0;ds=s1-s0;dq=q1-q0;A=s0*dq;B=ds*q0+dm;CC=ds*dq;delta=s1*q1+mu1-s0*q0-mu0;ident=float(np.max(abs(delta-A-B-CC)));assert ident<1e-9
 # Reconstruct the actual GPU float32 inverse from saved float32 q/stats.
 p0=(data['q0']*data['s0']+data['mu0']).astype(np.float32);p1=(data['q1']*data['s1']+data['mu1']).astype(np.float32);e0=p0.astype(np.float64)-Y;e1=p1.astype(np.float64)-Y;delta_actual=p1.astype(np.float64)-p0;loss0=np.mean(e0**2,axis=(1,2));loss1=np.mean(e1**2,axis=(1,2));assert np.allclose(loss1,deployed_loss,atol=1e-7,rtol=1e-5);roundtrip=float(np.max(abs(delta_actual-delta)));assert np.allclose(delta_actual,delta,atol=1e-4,rtol=1e-5)
 lm=np.mean((data['pmean'].astype(np.float64)-Y)**2,axis=(1,2));ls=np.mean((data['pscale'].astype(np.float64)-Y)**2,axis=(1,2));extra=loss1-loss0;energy=np.mean(delta_actual**2,axis=(1,2));interaction=2*np.mean(e0*delta_actual,axis=(1,2));assert np.max(abs(extra-energy-interaction))<1e-9
 W,b,c=affine(m);theory=c[None,:,None]*dm+b[None,:,None]*ds;afferr=float(np.max(abs(delta_actual-theory)));assert np.allclose(delta_actual,theory,atol=1e-4,rtol=1e-5);G=np.array([[c@c,c@b],[c@b,b@b]]);quad=np.mean((dm**2*G[0,0]+2*dm*ds*G[0,1]+ds**2*G[1,1])/H,axis=(1,2));cross=2*np.mean(e0*theory,axis=(1,2));weighted=float(abs((quad+cross).mean()-extra.mean()));assert weighted<1e-5
 norms=[np.sqrt(np.mean(v*v,axis=1)) for v in [A,B,CC,delta]];den=sum(norms[:3]);ratio=np.divide(norms[3],den,out=np.full_like(den,np.nan),where=den>0);cancel=1-ratio
 full=np.load(D/'scaled_full_AFTER_TEST.npy',mmap_mode='r')[bank.origins[:,None]+np.arange(-L,0)];rawmu=full.mean(1,keepdims=True);rawsd=np.sqrt(full.var(1,keepdims=True)+EPS);ci=boot(extra);rci=boot(extra,loss0)
 masked=bank.mask(np.arange(len(bank.origins)),5);observed_count=masked.sum();z0=(full.astype(np.float64)-mu0)/s0;z1=(full.astype(np.float64)-mu1)/s1
 r={'training_deleted_count':train_d,'evaluation_deleted_count':eval_d,'seed':seed,'method':method,'condition':'late','evidence_role':'matched' if train_d==eval_d else 'frozen30_distribution_shift','actual_MSE':float(loss1.mean()),'reference_MSE_OFFLINE':float(loss0.mean()),'extra_MSE':float(extra.mean()),'relative_extra_MSE':float(extra.mean()/loss0.mean()),'extra_CI_low':float(ci[0]),'extra_CI_high':float(ci[1]),'relative_extra_CI_low':float(rci[0]),'relative_extra_CI_high':float(rci[1]),'mean_only_extra_MSE':float((lm-loss0).mean()),'scale_only_extra_MSE':float((ls-loss0).mean()),'location_scale_interaction_MSE':float((extra-(lm-loss0)-(ls-loss0)).mean()),'mean_estimation_MSE_raw':float(np.mean((mu1-rawmu)**2)),'scale_estimation_MSE_raw':float(np.mean((s1-rawsd)**2)),'observed_representation_RMSE':float(np.sqrt(np.sum(np.where(masked,(z1-z0)**2,0))/observed_count)),'q_displacement_RMSE':float(np.sqrt(np.mean(dq**2))),'prediction_displacement_RMSE':float(np.sqrt(np.mean(delta_actual**2))),'A_L2_RMS_H':float(np.mean(norms[0])),'B_L2_RMS_H':float(np.mean(norms[1])),'C_L2_RMS_H':float(np.mean(norms[2])),'net_L2_RMS_H':float(np.mean(norms[3])),'cancellation_mean_defined':float(np.nanmean(cancel)) if np.isfinite(cancel).any() else None,'cancellation_undefined_units':int((~np.isfinite(cancel)).sum()),'displacement_energy':float(energy.mean()),'prediction_error_interaction':float(interaction.mean()),'dual_float64_identity_max_abs':ident,'inverse_float32_roundtrip_max_abs':roundtrip,'affine_displacement_max_abs':afferr,'weighted_loss_identity_error':weighted,'Gram_G_raw':G.tolist()}
 r.update({'mean_only_MSE_OFFLINE':float(lm.mean()),'scale_only_MSE_OFFLINE':float(ls.mean()),'loss_identity_max_abs':float(np.max(abs(extra-energy-interaction))),'sensitivity_weighted_displacement_energy':float(quad.mean()),'affine_prediction_error_interaction':float(cross.mean())})
 data.update(loss0=loss0,loss1=loss1,loss_mean_only=lm,loss_scale_only=ls,displacement_energy_perorigin=energy,error_interaction_perorigin=interaction,A_RMS_per_origin_channel=norms[0],B_RMS_per_origin_channel=norms[1],C_RMS_per_origin_channel=norms[2],net_RMS_per_origin_channel=norms[3],cancellation_per_origin_channel=cancel,W=W,b=b,c=c,G=G)
 np.savez_compressed(out/'late_mechanism_PRIVATE.npz',**data);save(out/'mechanism.json',r);return r
allrows=[];mechanisms=[]
for train_d in RATES:
 sel=next(s for s in selection if s['deleted_count']==train_d)
 for seed in SEEDS:
  for method in sel['deployment_checkpoint_methods']:
   check_budget();u=R/'runs'/str(train_d)/str(seed)/method;m=Model(method).cuda();m.load_state_dict(torch.load(u/'best.pt',map_location='cuda',weights_only=True)['model']);m.eval();mechanism_method=method in ['M2','M3',f"M4_{sel['M4_Forecast_kappa']}"]
   for eval_d in (RATES if train_d==29 else [train_d]):
    bank=Bank('test',seed,eval_d)
    for k in (range(6) if eval_d==train_d else range(1,6)):
     out=S/str(train_d)/str(seed)/method/str(eval_d)/CONDS[k];out.mkdir(parents=True,exist_ok=True);metricfile=out/'metrics.json';late=(k==5 and mechanism_method)
     if metricfile.exists():
      r=load(metricfile);a=np.load(out/'losses.npz');mse=a['MSE_perorigin'];actual={}
      if late:actual={key:a[key] for key in ['q1','mu1','s1']}
     else:
      kind='matched_deploy' if train_d==eval_d else 'frozen_deploy';budget_cell(kind,math.ceil(len(bank.origins)/BATCH));mse,mae,actual=deployed(m,bank,k,late);np.savez_compressed(out/'losses.npz',origins=bank.origins,MSE_perorigin=mse,MAE_perorigin=mae,**actual);r={'training_deleted_count':train_d,'evaluation_deleted_count':eval_d,'seed':seed,'method':method,'aliases':labels(sel,method),'condition':CONDS[k],'evidence_role':'matched' if train_d==eval_d else 'frozen30_distribution_shift','MSE':float(mse.mean()),'MAE':float(mae.mean()),'origins':len(bank.origins),'channels':C,'checkpoint_SHA256':sha(u/'best.pt'),'loss_array_SHA256':sha(out/'losses.npz')};save(metricfile,r)
     allrows.append(r)
     if late:
      if (out/'mechanism.json').exists():mm=load(out/'mechanism.json')
      else:
       kind='matched_offline_extra' if train_d==eval_d else 'frozen_offline_extra';budget_cell(kind,3*math.ceil(len(bank.origins)/BATCH));bb=load(R/'budget.json');bb['test_cells']+=2;bb['test_kinds'][kind]+=2;assert bb['test_cells']<=723;save(R/'budget.json',bb);mm=mechanism(m,bank,actual,mse,train_d,eval_d,seed,method,out)
      mechanisms.append(mm)
     sync();assert torch.cuda.max_memory_reserved()/2**30<=6.5
    usage=load(R/'budget.json');usage['evaluation_CPU_sampled_peak_RSS_MiB']=max(usage.get('evaluation_CPU_sampled_peak_RSS_MiB',0),rss_mib());usage['evaluation_GPU_peak_reserved_MiB']=max(usage.get('evaluation_GPU_peak_reserved_MiB',0),torch.cuda.max_memory_reserved()/2**20);save(R/'budget.json',usage)
    print('EVAL_COMPLETE',train_d,seed,method,'eval',eval_d,'regularcells',len(allrows),'mechanisms',len(mechanisms),flush=True)
   del m;gc.collect();torch.cuda.empty_cache()
save(R/'all_deployable_metrics.json',allrows);save(R/'all_mechanism_metrics.json',mechanisms);bgt=load(R/'budget.json');bgt['GPU_wall_upper_s']+=time.perf_counter()-T;bgt['evaluation_wall_upper_s']=bgt.get('evaluation_wall_upper_s',0)+time.perf_counter()-T;save(R/'budget.json',bgt);save(R/'test_complete.json',{'UTC':stamp(),'deploy_cells':len(allrows),'mechanism_cases':len(mechanisms),'extra_offline_cells':3*len(mechanisms),'all_cells':len(allrows)+3*len(mechanisms),'single_frozen_phase':True,'no_posttest_tuning':True,'elapsed_s':time.perf_counter()-T});print('TEST_COMPLETE',len(allrows),len(mechanisms),'allcells',len(allrows)+3*len(mechanisms),flush=True)
