from core27 import *
import gc
assert not (R/'test_opened.json').exists();prepare(False);frozen=[];cache={};initial={}
# Native H192 actual interface/resource preflight, before any test access.
torch.manual_seed(2301);m=model('CoIFNet',192,'native');v=bank(192,2301,'train');bb=nativebatch(v,np.arange(2),5);m.train();ls,p=m(bb);assert p.shape==(2,192,7) and torch.isfinite(ls['loss']);ls['loss'].backward();assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None);sync();save(R/'coif_preflight.json',{'UTC':stamp(),'H192_prediction_shape':list(p.shape),'real_CUDA_forward_backward':True,'native_model_source_unmodified':True,'zero_optimizer_steps':True,'include_H192_before_test':True});del m,v,bb;gc.collect();torch.cuda.empty_cache()
for bone,H in load(R/'protocol.json')['tasks']+[['CoIFNet',96],['CoIFNet',192]]:
 for seed in [2301,2302,2303]:
  if (H,seed) not in cache:cache[H,seed]=(bank(H,seed,'train'),bank(H,seed,'validation'))
  tr,va=cache[H,seed]
  for method in (['native'] if bone=='CoIFNet' else load(R/'protocol.json')['methods']):
   u=R/'runs'/bone/str(H)/str(seed)/method;u.mkdir(parents=True,exist_ok=True);assert not (u/'result.json').exists();b=load(R/'budget.json');assert b['fits']<78 and b['GPU_training_s']<10600;torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);m=model(bone,H,method);init=state_sha(m if bone=='CoIFNet' else m.base);key=(bone,H,seed);assert key not in initial or initial[key]==init;initial[key]=init;opt=torch.optim.Adam(m.parameters(),lr=.001);batch=128 if bone=='DLinear' else 64;N=len(tr['targets']);best=np.inf;stale=steps=0;logs=[];rss=0;reason='maximum_epochs';sync();ts=time.perf_counter();torch.cuda.reset_peak_memory_stats();save(u/'before_fit.json',{'UTC':stamp(),'protocol_SHA256':sha(R/'protocol.json'),'initial_base_SHA256':init,'batch':batch,'parameters':sum(q.numel() for q in m.parameters()),'test_not_open':not (R/'test_opened.json').exists()})
   for ep in range(40):
    m.train();order=np.random.default_rng(seed+ep).permutation(N);mode=(np.arange(N)+ep+seed)%6;total=0.;gmax=0.;clip=0
    for j in range(0,N,batch):
     ix=order[j:j+batch];xx=np.empty_like(tr['x0'][ix]);mm=np.empty_like(tr['m0'][ix])
     for k in range(6):
      wh=mode[ix]==k
      if wh.any():xx[wh]=tr[f'x{k}'][ix[wh]];mm[wh]=tr[f'm{k}'][ix[wh]]
     opt.zero_grad(set_to_none=True)
     if bone=='CoIFNet':
      bb=nativebatch(tr,ix,0);bb['input_x']=torch.as_tensor(np.where(mm,xx,0),device='cuda');bb['mask_x']=torch.as_tensor(mm.astype(np.float32),device='cuda');ls,pp=m(bb);loss=ls['loss']
     else:loss=(m(torch.as_tensor(xx,device='cuda'),torch.as_tensor(mm,device='cuda'))-torch.as_tensor(tr['targets'][ix],device='cuda')).square().mean()
     assert torch.isfinite(loss);loss.backward();gn=float(torch.nn.utils.clip_grad_norm_(m.parameters(),1));assert np.isfinite(gn);opt.step();steps+=1;total+=float(loss.detach())*len(ix);gmax=max(gmax,gn);clip+=gn>1;rss=max(rss,memory()[0]/2**20)
    vals=[float(np.mean((forecast(m,bone,va,k).astype(np.float64)-va['targets'])**2)) for k in range(6)];value=float(np.mean(vals));chosen=value<best-1e-6
    if chosen:best=value;stale=0;torch.save({'model':m.state_dict(),'optimizer':opt.state_dict(),'epoch':ep+1,'steps':steps,'validation_MSE':value},u/'best.pt')
    else:stale+=1
    logs.append({'epoch':ep+1,'training_loss':total/N,'training_loss_type':'native_jointMAE' if bone=='CoIFNet' else 'MSE','validation_MSE':value,'validation_cells':vals,'learning_rate':.001,'optimizer_steps':steps,'gradient_norm_max':gmax,'clipped_steps':clip,'checkpoint_selected':chosen});save(u/'epochs.json',logs)
    if ep+1>=8 and stale>=6:reason='patience_exhausted';break
    if b['GPU_training_s']+time.perf_counter()-ts>10600:raise RuntimeError('budget before test stop')
   sync();fit=time.perf_counter()-ts;ck=torch.load(u/'best.pt',map_location='cpu',weights_only=True);q={'backbone':bone,'H':H,'seed':seed,'method':method,'epochs':len(logs),'best_epoch':ck['epoch'],'validation_MSE':best,'fit_s':fit,'optimizer_steps':steps,'stop_reason':reason,'GPU_peak_allocated_MiB':torch.cuda.max_memory_allocated()/2**20,'GPU_peak_reserved_MiB':torch.cuda.max_memory_reserved()/2**20,'CPU_sampled_peak_RSS_MiB':rss,'checkpoint_SHA256':sha(u/'best.pt'),'initial_base_SHA256':init,'parameters':sum(p.numel() for p in m.parameters())};save(u/'result.json',q);frozen.append(q|{'path':str(u.relative_to(P))});b['fits']+=1;b['GPU_training_s']+=fit;b['events'].append(q);save(R/'budget.json',b);print('FIT',bone,H,seed,method,len(logs),round(fit,2),flush=True);del m,opt,ck;gc.collect();torch.cuda.empty_cache()
sel=[]
for bone,H in load(R/'protocol.json')['tasks']:
 cc=[{'kappa':k,'three_seed_validation_MSE':float(np.mean([q['validation_MSE'] for q in frozen if q['backbone']==bone and q['H']==H and q['method']==f'M4_{k}']))} for k in [0,8,32,96]];sel.append({'backbone':bone,'H':H,'chosen_kappa':min(cc,key=lambda q:(q['three_seed_validation_MSE'],q['kappa']))['kappa'],'all_candidates':cc})
save(R/'all_training_and_selection_frozen.json',{'UTC':stamp(),'protocol_SHA256':sha(R/'protocol.json'),'all_checkpoints':frozen,'selection':sel,'test_never_opened':not (R/'test_opened.json').exists()});print('ALL78_AND_SELECTION_FROZEN',sel,flush=True)
