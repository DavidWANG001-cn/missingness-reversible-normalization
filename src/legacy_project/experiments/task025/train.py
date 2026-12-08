from core25 import *
from process_memory import memory
import gc
assert not (R/'training_complete.json').exists();p=load(R/'protocol.json');START=time.perf_counter();cache={};selection=[]
# Dataset-level finite moment-risk selection uses validation histories only.
t=time.perf_counter()
for ds in ['ETTh1','Weather']:
 scores=[]
 for kappa in p['kappa_candidates']:
  losses=[]
  for seed in p['seeds']:
   key=(ds,seed)
   if key not in cache:cache[key]=data(ds,seed)
   a,bank,mu,second=cache[key];v=bank['validation'];model=Model('DLinear',len(mu),'M4',a['scale_floor'],mu,second,kappa)
   fullmu=v['clean'].mean(1);fullsd=np.sqrt(v['clean'].var(1)+1e-5)
   for i in range(6):
    mm,ss=model_statistics(model,v[f'x{i}'],v[f'm{i}'],'cpu');losses.append(float(np.mean((mm[:,0]-fullmu)**2+(ss[:,0]-fullsd)**2)))
  scores.append({'kappa':kappa,'validation_moment_risk':float(np.mean(losses))})
 best=min(scores,key=lambda q:(q['validation_moment_risk'],q['kappa']));selection.append({'dataset':ds,'chosen_kappa':best['kappa'],'all_candidates':scores,'no_forecast_targets_used':True})
save(R/'kappa_selection.json',selection);b=load(R/'budget.json');b['CPU_diagnostic_wall_s']+=time.perf_counter()-t;save(R/'budget.json',b)
# No exploration bank is loaded or scored before the entire60-fit matrix finishes.
for bone in p['backbones']:
 for ds in p['datasets']:
  for seed in p['seeds']:
   a,bank,mu,second=cache[(ds,seed)];kappa=next(q['chosen_kappa'] for q in selection if q['dataset']==ds)
   for method in p['methods']:
    u=R/'runs'/ds/bone/str(seed)/method;u.mkdir(parents=True,exist_ok=True);assert not (u/'best.pt').exists();torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);model=Model(bone,len(mu),method,a['scale_floor'],mu,second,kappa).to(DEVICE);initial=state_sha(model.base);opt=torch.optim.Adam(model.parameters(),lr=.001);batch=p['batch'][bone];N=len(bank['train']['targets']);best=np.inf;stale=steps=0;logs=[];stop='maximum_epochs';b=load(R/'budget.json');assert b['fits_started']<60 and b['GPU_training_wall_s']<7140;b['fits_started']+=1;save(R/'budget.json',b);save(u/'before_fit.json',{'dataset':ds,'backbone':bone,'seed':seed,'method':method,'kappa':kappa if method=='M4' else None,'protocol_SHA256':sha(R/'protocol.json'),'initial_base_SHA256':initial,'parameters':sum(v.numel() for v in model.parameters()),'train_windows':N,'batch':batch,'no_exploration_selection':True});sync();ts=time.perf_counter();rss=0.;torch.cuda.reset_peak_memory_stats()
    for epoch in range(40):
     model.train();order=np.random.default_rng(seed+epoch).permutation(N);mode=(np.arange(N)+epoch+seed)%6;total=0.;gmax=0.;clipped=0
     for j in range(0,N,batch):
      ix=order[j:j+batch];xx=np.empty_like(bank['train']['x0'][ix]);mm=np.empty_like(bank['train']['m0'][ix])
      for k in range(6):
       which=mode[ix]==k
       if which.any():xx[which]=bank['train'][f'x{k}'][ix[which]];mm[which]=bank['train'][f'm{k}'][ix[which]]
      x=torch.as_tensor(xx,device=DEVICE);m=torch.as_tensor(mm,device=DEVICE);y=torch.as_tensor(bank['train']['targets'][ix],device=DEVICE);opt.zero_grad(set_to_none=True);loss=(model(x,m)-y).square().mean();assert torch.isfinite(loss);loss.backward();gn=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1));assert np.isfinite(gn);opt.step();steps+=1;total+=float(loss.detach())*len(ix);gmax=max(gmax,gn);clipped+=gn>1;rss=max(rss,memory()[0]/2**20)
     model.eval();vals=[float(np.mean((predict(model,bank['validation'][f'x{k}'],bank['validation'][f'm{k}'],DEVICE).astype(np.float64)-bank['validation']['targets'])**2)) for k in range(6)];vl=float(np.mean(vals));ib=vl<best-1e-6
     if ib:best=vl;stale=0;torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'epoch':epoch+1,'steps':steps,'validation_MSE':vl},u/'best.pt')
     else:stale+=1
     logs.append({'epoch':epoch+1,'training_MSE':total/N,'validation_MSE':vl,'validation_cells':vals,'learning_rate':.001,'optimizer_steps':steps,'gradient_norm_max':gmax,'clipped_steps':clipped,'checkpoint_selected':ib});save(u/'epochs.json',logs)
     if epoch+1>=8 and stale>=6:stop='patience_exhausted';break
     if load(R/'budget.json')['GPU_training_wall_s']+time.perf_counter()-ts>7140:stop='GPU_budget';break
    sync();fit=time.perf_counter()-ts;b=load(R/'budget.json');b['GPU_training_wall_s']+=fit;b['fits_completed']+=1;b['events'].append({'dataset':ds,'backbone':bone,'seed':seed,'method':method,'fit_s':fit});save(R/'budget.json',b);save(u/'result.json',{'status':'success' if stop!='GPU_budget' else 'budget_stop','dataset':ds,'backbone':bone,'seed':seed,'method':method,'epochs':len(logs),'best_epoch':torch.load(u/'best.pt',map_location='cpu',weights_only=True)['epoch'],'optimizer_steps':steps,'best_validation_MSE':best,'stop_reason':stop,'fit_s':fit,'GPU_peak_allocated_MiB':torch.cuda.max_memory_allocated()/2**20,'GPU_peak_reserved_MiB':torch.cuda.max_memory_reserved()/2**20,'CPU_sampled_peak_RSS_MiB':rss,'checkpoint_SHA256':sha(u/'best.pt'),'initial_base_SHA256':initial,'kappa':kappa if method=='M4' else None});print('FIT_DONE',ds,bone,seed,method,len(logs),round(fit,2),flush=True);del model,opt;gc.collect();torch.cuda.empty_cache()
    if stop=='GPU_budget':raise RuntimeError('Budget stop, no expansion')
save(R/'training_complete.json',{'fits':60,'all_success':True,'no_exploration_scores_seen':True,'runner_wall_s':time.perf_counter()-START});print('ALL60_TRAINED')
