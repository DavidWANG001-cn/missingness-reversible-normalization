from core26 import *
import gc
p=load(R/'protocol.json');START=time.perf_counter();assert not (R/'selection_frozen.json').exists();cache={}
for bone in p['backbones']:
 for ds in p['datasets']:
  for seed in p['seeds']:
   if (ds,seed) not in cache:
    a,tr,mu,second=data(ds,seed,'train');_,va,_,_=data(ds,seed,'validation');cache[(ds,seed)]=(a,tr,va,mu,second)
   a,tr,va,mu,second=cache[(ds,seed)];old=load(PREV/'runs'/ds/bone/str(seed)/'M4/result.json')
   for kappa in p['new_kappa']:
    u=R/'runs'/ds/bone/str(seed)/str(kappa);u.mkdir(parents=True,exist_ok=True);assert not (u/'best.pt').exists();torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);model=Model(bone,len(mu),'M4',a['scale_floor'],mu,second,kappa).to(DEVICE);initial=state_sha(model.base);assert initial==old['initial_base_SHA256'];opt=torch.optim.Adam(model.parameters(),lr=.001);batch=128 if bone=='DLinear' else 64;N=len(tr['targets']);logs=[];best=np.inf;stale=steps=0;stop='maximum_epochs';rss=0.;b=load(R/'budget.json');assert b['fits_started']<36 and b['GPU_training_wall_s']<10680;b['fits_started']+=1;save(R/'budget.json',b);save(u/'before_fit.json',{'UTC':__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),'protocol_SHA256':sha(R/'protocol.json'),'dataset':ds,'backbone':bone,'seed':seed,'kappa':kappa,'initial_base_SHA256':initial,'same_Task025_initial':True,'parameters':sum(v.numel() for v in model.parameters()),'batch':batch});sync();ts=time.perf_counter();torch.cuda.reset_peak_memory_stats()
    for epoch in range(40):
     model.train();order=np.random.default_rng(seed+epoch).permutation(N);mode=(np.arange(N)+epoch+seed)%6;total=0.;gmax=0.;clipped=0
     for j in range(0,N,batch):
      ix=order[j:j+batch];xx=np.empty_like(tr['x0'][ix]);mm=np.empty_like(tr['m0'][ix])
      for k in range(6):
       which=mode[ix]==k
       if which.any():xx[which]=tr[f'x{k}'][ix[which]];mm[which]=tr[f'm{k}'][ix[which]]
      x=torch.as_tensor(xx,device=DEVICE);mask=torch.as_tensor(mm,device=DEVICE);y=torch.as_tensor(tr['targets'][ix],device=DEVICE);opt.zero_grad(set_to_none=True);loss=(model(x,mask)-y).square().mean();assert torch.isfinite(loss);loss.backward();gn=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.));assert np.isfinite(gn);opt.step();steps+=1;total+=float(loss.detach())*len(ix);gmax=max(gmax,gn);clipped+=gn>1;rss=max(rss,memory()[0]/2**20)
     model.eval();vals=[float(np.mean((predict(model,va[f'x{k}'],va[f'm{k}'],DEVICE).astype(np.float64)-va['targets'])**2)) for k in range(6)];vl=float(np.mean(vals));ib=vl<best-1e-6
     if ib:best=vl;stale=0;torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'epoch':epoch+1,'steps':steps,'validation_MSE':vl,'validation_cells':vals},u/'best.pt')
     else:stale+=1
     logs.append({'epoch':epoch+1,'training_MSE':total/N,'validation_MSE':vl,'validation_cells':vals,'learning_rate':.001,'optimizer_steps':steps,'gradient_norm_max':gmax,'clipped_steps':clipped,'checkpoint_selected':ib});save(u/'epochs.json',logs)
     if epoch+1>=8 and stale>=6:stop='patience_exhausted';break
     if load(R/'budget.json')['GPU_training_wall_s']+time.perf_counter()-ts>10680:stop='GPU_budget';break
    sync();fit=time.perf_counter()-ts;bestcp=torch.load(u/'best.pt',map_location='cpu',weights_only=True);b=load(R/'budget.json');b['GPU_training_wall_s']+=fit;b['fits_completed']+=1;b['events'].append({'dataset':ds,'backbone':bone,'seed':seed,'kappa':kappa,'fit_s':fit});save(R/'budget.json',b);save(u/'result.json',{'status':'success' if stop!='GPU_budget' else stop,'dataset':ds,'backbone':bone,'seed':seed,'kappa':kappa,'epochs':len(logs),'best_epoch':bestcp['epoch'],'best_validation_MSE':best,'best_validation_cells':bestcp['validation_cells'],'stop_reason':stop,'optimizer_steps':steps,'fit_s':fit,'GPU_peak_allocated_MiB':torch.cuda.max_memory_allocated()/2**20,'GPU_peak_reserved_MiB':torch.cuda.max_memory_reserved()/2**20,'CPU_sampled_peak_RSS_MiB':rss,'initial_base_SHA256':initial,'checkpoint_SHA256':sha(u/'best.pt')});print('FIT_DONE',ds,bone,seed,kappa,len(logs),round(fit,2),flush=True);del model,opt,bestcp;gc.collect();torch.cuda.empty_cache()
    if stop=='GPU_budget':raise RuntimeError('budgetstop')
validation=[];selections=[]
for ds in p['datasets']:
 for bone in p['backbones']:
  candidates=[]
  for kappa in p['kappa_candidates']:
   vals=[]
   for seed in p['seeds']:
    f=(PREV/'runs'/ds/bone/str(seed)/'M4/result.json') if kappa==0 else (R/'runs'/ds/bone/str(seed)/str(kappa)/'result.json');q=load(f);vals.append(q['best_validation_MSE']);validation.append({'dataset':ds,'backbone':bone,'seed':seed,'kappa':kappa,'best_validation_MSE':q['best_validation_MSE'],'checkpoint_reference':str((f.parent/'best.pt').relative_to(P)),'checkpoint_SHA256':q['checkpoint_SHA256'],'reused_Task025':kappa==0})
   candidates.append({'kappa':kappa,'three_seed_mean_validation_MSE':float(np.mean(vals)),'all_seed_validation_MSE':vals})
  chosen=min(candidates,key=lambda q:(q['three_seed_mean_validation_MSE'],q['kappa']));selections.append({'dataset':ds,'backbone':bone,'chosen_kappa':chosen['kappa'],'candidates':candidates,'selection_uses_validation_only':True})
save(R/'validation_candidates.json',validation);save(R/'selection_frozen.json',{'UTC':__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),'protocol_SHA256':sha(R/'protocol.json'),'selection':selections,'new_exploration_scores_seen':False,'no_reselection_allowed':True});save(R/'training_complete.json',{'new_fits':36,'all_success':True,'runner_wall_s':time.perf_counter()-START});print('ALL36_FITS_AND_SELECTION_FROZEN',selections,flush=True)
