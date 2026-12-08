from core import *
import copy,gc
from process_memory import memory,total_memory
assert load(R/'training_protocol_frozen.json')['max_epochs']==40;assert load(O/'synthetic_math_validation.json')['passed'];DEVICE='cuda';CACHE={};started=time.perf_counter();executed=[]
def one(ds,seed,kind,norm,data):
 a,bank,targets,clean=data;C=targets['train'].shape[-1];u=R/'runs'/ds/kind/str(seed)/norm;u.mkdir(parents=True,exist_ok=True);b=load(R/'budget.json');assert b['fits_started']<48 and b['GPU_training_wall_s']<14400-60
 torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);model=Forecast(kind,C,norm,a['scale_floor']).to(DEVICE);initial=state_sha(model.base);basepath=R/'initial'/f'{ds}_{kind}_{seed}.pt';basepath.parent.mkdir(exist_ok=True)
 if basepath.exists():
  old=torch.load(basepath,map_location='cpu',weights_only=True);assert old['state_sha']==initial
 else:torch.save({'model':copy.deepcopy({k:v.cpu() for k,v in model.base.state_dict().items()}),'state_sha':initial},basepath)
 opt=torch.optim.Adam(model.parameters(),lr=.001);batch=128 if kind=='DLinear' else 64;N=len(targets['train']);best=np.inf;stale=0;epochs=[];steps=0;fit_start=time.perf_counter();peak_cpu=0.;torch.cuda.reset_peak_memory_stats();b['fits_started']+=1;save(R/'budget.json',b)
 save(u/'before_fit.json',{'utc':stamp(),'protocol_SHA256':sha(R/'training_protocol_frozen.json'),'dataset':ds,'seed':seed,'backbone':kind,'normalization':norm,'initial_backbone_SHA256':initial,'parameters':sum(p.numel() for p in model.parameters()),'batch_size':batch,'train_windows':N,'validation_windows':len(targets['validation']),'test_used_for_training_selection':False})
 stop='maximum_epochs';aborted=False
 for epoch in range(40):
  model.train();order=np.random.default_rng(seed+epoch).permutation(N);mode=(np.arange(N)+epoch+seed)%10;total=0.;gmax=0.;clipped=0;lr=opt.param_groups[0]['lr'];epoch_start=time.perf_counter()
  for j in range(0,N,batch):
   ix=order[j:j+batch];xx=np.empty_like(bank[0]['train'][0][ix]);mm=np.empty_like(bank[0]['train'][1][ix])
   for key in range(10):
    which=mode[ix]==key
    if which.any():xx[which]=bank[key]['train'][0][ix[which]];mm[which]=bank[key]['train'][1][ix[which]]
   x=torch.as_tensor(xx,device=DEVICE);mask=torch.as_tensor(mm,device=DEVICE);y=torch.as_tensor(targets['train'][ix],device=DEVICE);opt.zero_grad(set_to_none=True);pred=model(x,mask);loss=(pred-y).square().mean()
   if not torch.isfinite(loss):stop='nonfinite_loss';aborted=True;break
   loss.backward();gn=torch.nn.utils.clip_grad_norm_(model.parameters(),1.);gn=float(gn)
   if not np.isfinite(gn):stop='nonfinite_gradient';aborted=True;break
   opt.step();steps+=1;total+=float(loss.detach())*len(ix);gmax=max(gmax,gn);clipped+=gn>1.
   peak_cpu=max(peak_cpu,memory()[0]/2**20)
   if load(R/'budget.json')['GPU_training_wall_s']+time.perf_counter()-fit_start>14360:stop='GPU_budget';aborted=True;break
  if aborted:break
  model.eval();vals=[]
  for key in range(10):
   p=predict(model,*bank[key]['validation'],DEVICE);vals.append(float(np.mean((p.astype(np.float64)-targets['validation'])**2)))
  vl=float(np.mean(vals));isbest=vl<best-1e-6
  if isbest:best=vl;stale=0;torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'epoch':epoch+1,'steps':steps,'seed':seed,'validation_MSE':vl},u/'best.pt')
  else:stale+=1
  epochs.append({'epoch':epoch+1,'training_MSE':total/N,'validation_MSE':vl,'validation_cells':vals,'learning_rate':lr,'optimizer_steps':steps,'gradient_norm_max_before_clip':gmax,'clipped_steps':clipped,'best_so_far':isbest,'epoch_wall_s':time.perf_counter()-epoch_start});save(u/'epochs.json',epochs)
  if epoch==0 or (epoch+1)%10==0:print(ds,kind,seed,norm,'epoch',epoch+1,'val',round(vl,6),flush=True)
  if epoch+1>=8 and stale>=6:stop='patience_exhausted';break
 sync();fit_s=time.perf_counter()-fit_start;b=load(R/'budget.json');b['GPU_training_wall_s']+=fit_s;b['events'].append({'type':'fit','dataset':ds,'model':kind,'seed':seed,'normalization':norm,'wall_s':fit_s,'stop_reason':stop,'end_utc':stamp()});save(R/'budget.json',b)
 if not (u/'best.pt').exists():save(u/'result.json',{'status':'failed','stop_reason':stop,'fit_s':fit_s});return None
 checkpoint=torch.load(u/'best.pt',map_location=DEVICE,weights_only=True);model.load_state_dict(checkpoint['model']);model.eval();payload={'origins':a['exploration_origins'],'y_true':targets['exploration']};scores=[];infer=[]
 for key in range(10):
  sync();t=time.perf_counter();p=predict(model,*bank[key]['exploration'],DEVICE);sync();seconds=time.perf_counter()-t;payload[f'prediction_{key}']=p;payload[f'mean_{key}'],payload[f'scale_{key}']=model_statistics(model,*bank[key]['exploration'],DEVICE);err=p.astype(np.float64)-targets['exploration'];scores.append({'condition':CONDITIONS[key//2],'imputer':IMPUTERS[key%2],'MSE':float(np.mean(err**2)),'MAE':float(np.mean(abs(err))),'inference_s':seconds,'per_variable_MSE':np.mean(err**2,axis=(0,1)),'per_variable_MAE':np.mean(abs(err),axis=(0,1)),'per_variable_original_unit_MSE':np.mean(err**2,axis=(0,1))*a['std']**2,'per_variable_original_unit_MAE':np.mean(abs(err),axis=(0,1))*a['std'],'per_lead_MSE':np.mean(err**2,axis=(0,2))});infer.append(seconds)
 np.savez_compressed(u/'predictions.npz',**payload);result={'status':'success_budget_stopped' if aborted else 'success','dataset':ds,'backbone':kind,'seed':seed,'normalization':norm,'epochs':len(epochs),'best_epoch':checkpoint['epoch'],'best_validation_MSE':best,'stop_reason':stop,'maximum_epoch_reached':len(epochs)==40,'optimizer_steps':steps,'fit_s':fit_s,'CPU_peak_RSS_MiB_sampled_batch_boundary':peak_cpu,'GPU_peak_allocated_MiB':torch.cuda.max_memory_allocated()/2**20,'GPU_peak_reserved_MiB':torch.cuda.max_memory_reserved()/2**20,'parameters':sum(p.numel() for p in model.parameters()),'batch_size':batch,'initial_backbone_SHA256':initial,'checkpoint_SHA256':sha(u/'best.pt'),'predictions_SHA256':sha(u/'predictions.npz'),'metric_coordinates':'common frozen Task013 training standardized coordinates','metrics':scores,'training_definition_same_as_inference':True,'affine':False,'internal_PatchTST_RevIN':False if kind=='PatchTST' else None};save(u/'result.json',result);b=load(R/'budget.json');b['fits_completed']+=1;save(R/'budget.json',b);print('FIT_DONE',ds,kind,seed,norm,len(epochs),round(fit_s,2),flush=True);del model,opt;gc.collect();torch.cuda.empty_cache();return result
def getdata(ds,seed):
 key=(ds,seed)
 if key not in CACHE:CACHE[key]=data_bank(ds,seed)
 return CACHE[key]
phases=[('DLinear',['N1','N2','N0','N3']),('PatchTST',['N1','N2']),('PatchTST',['N0','N3'])]
for phase,(kind,norms) in enumerate(phases):
 if phase==2:
  core=[x for x in executed if x['backbone']=='PatchTST'];b=load(R/'budget.json');projected=2*max(x['fit_s'] for x in core)*12;passed=projected<14400-b['GPU_training_wall_s'] and max(x['GPU_peak_allocated_MiB'] for x in core)<6144 and memory()[0]<.65*total_memory();save(R/'PatchTST_extra_resource_gate.json',{'passed':passed,'projected_remaining_s':projected,'remaining_budget_s':14400-b['GPU_training_wall_s'],'based_on':'resource measurements only; no exploration scores','utc':stamp()})
  if not passed:break
 for ds in ['ETTh1','Weather']:
  for seed in [2301,2302,2303]:
   for norm in norms:
    result=one(ds,seed,kind,norm,getdata(ds,seed))
    if result is None or result['status']!='success':save(R/'training_stop.json',{'reason':'fit failed or budget stop; preserve completed pairs, no further automatic fitting'});sys.exit(2)
    executed.append(result)
save(R/'training_complete.json',{'fits_completed':len(executed),'wall_total_s_including_data_evaluation_IO':time.perf_counter()-started,'all_success':True});print('TRAINING_FINISHED',len(executed),flush=True)
