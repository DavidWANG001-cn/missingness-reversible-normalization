from core31 import *
import gc,csv
assert (R/'gate3_preflight.json').exists() and load(R/'gate3_preflight.json')['passed'];assert not (R/'test_opened.json').exists();assert sha(O/'task031_protocol.json')==(R/'protocol.sha256').read_text();check_budget();initial={};start=time.perf_counter()
ledger=[]
for d in RATES:
 for seed in SEEDS:
  tr=Bank('train',seed,d);va=Bank('validation',seed,d)
  for method in METHODS:
   u=R/'runs'/str(d)/str(seed)/method;u.mkdir(parents=True,exist_ok=True)
   if (u/'result.json').exists():
    r=load(u/'result.json');assert r['status']=='success' and sha(u/'best.pt')==r['checkpoint_SHA256'];ledger.append(r);continue
   check_budget();bgt=load(R/'budget.json');assert bgt['fits_started']<72;bgt['fits_started']+=1;save(R/'budget.json',bgt)
   torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);m=Model(method).cuda();init=state_sha(m.base);assert seed not in initial or initial[seed]==init;initial[seed]=init;opt=torch.optim.Adam(m.parameters(),lr=.001,weight_decay=0);N=len(tr.origins);best=float('inf');stale=steps=0;logs=[];stop='maximum_epochs';sync();t=time.perf_counter();torch.cuda.reset_peak_memory_stats();peakrss=rss_mib();save(u/'before_fit.json',{'UTC':stamp(),'protocol_SHA256':sha(O/'task031_protocol.json'),'initial_base_SHA256':init,'parameters':sum(v.numel() for v in m.parameters()),'dataset':'LSTNet Traffic','deleted_count':d,'seed':seed,'method':method,'batch':BATCH,'train_windows':N,'test_opened':False})
   for ep in range(40):
    m.train();order=np.random.default_rng(seed+ep).permutation(N);mode=(np.arange(N)+ep+seed)%6;total=0.;gmax=0.;clips=0
    for j in range(0,N,BATCH):
     ix=order[j:j+BATCH];x,mask,y,_=tr.batch(ix,mode[ix]);opt.zero_grad(set_to_none=True);loss=(m(x,mask)-y).square().mean();assert torch.isfinite(loss);loss.backward();gn=float(torch.nn.utils.clip_grad_norm_(m.parameters(),1));assert math.isfinite(gn);opt.step();steps+=1;total+=float(loss.detach())*len(ix);gmax=max(gmax,gn);clips+=gn>1
    m.eval();vals=validation(m,va);vl=float(np.mean(vals));chosen=vl<best-1e-6
    if chosen:best=vl;stale=0;torch.save({'model':m.state_dict(),'optimizer':opt.state_dict(),'epoch':ep+1,'steps':steps,'validation_MSE':vl},u/'best.pt')
    else:stale+=1
    peakrss=max(peakrss,rss_mib());reserved=torch.cuda.max_memory_reserved()/2**30;assert reserved<=6.5
    logs.append({'epoch':ep+1,'training_MSE':total/N,'validation_MSE':vl,'validation_cells':vals,'checkpoint_selected':chosen,'learning_rate':.001,'optimizer_steps':steps,'gradient_norm_max':gmax,'clipped_steps':clips,'elapsed_s':time.perf_counter()-t});save(u/'epochs.json',logs)
    if (ep+1)%5==0:print('EPOCH',d,seed,method,ep+1,round(time.perf_counter()-t,1),flush=True)
    if ep+1>=8 and stale>=6:stop='patience_exhausted';break
    assert load(R/'budget.json')['GPU_wall_upper_s']+time.perf_counter()-t<43200
   sync();fit_s=time.perf_counter()-t;ck=torch.load(u/'best.pt',map_location='cpu',weights_only=True);r={'fit_id':f'd{d}_s{seed}_{method}','dataset':'LSTNet Traffic','backbone':'DLinear','L':L,'H':H,'deleted_count':d,'seed':seed,'method':method,'status':'success','epochs':len(logs),'best_epoch':ck['epoch'],'validation_MSE':best,'best_validation_cells':logs[ck['epoch']-1]['validation_cells'],'optimizer_steps':steps,'stop_reason':stop,'fit_s':fit_s,'GPU_peak_allocated_MiB':torch.cuda.max_memory_allocated()/2**20,'GPU_peak_reserved_MiB':torch.cuda.max_memory_reserved()/2**20,'CPU_sampled_peak_RSS_MiB':peakrss,'checkpoint_SHA256':sha(u/'best.pt'),'initial_base_SHA256':init};save(u/'result.json',r);ledger.append(r);bgt=load(R/'budget.json');bgt['fits_completed']+=1;bgt['GPU_wall_upper_s']+=fit_s;bgt['events'].append(r);save(R/'budget.json',bgt)
   with (O/'task031_training_ledger.csv').open('w',newline='',encoding='utf-8-sig') as f:w=csv.DictWriter(f,fieldnames=list(r));w.writeheader();w.writerows(ledger)
   print('FIT_DONE',len(ledger),d,seed,method,len(logs),round(fit_s,2),'s',flush=True)
   if len(ledger)==1:
    elapsed=(datetime.datetime.now(datetime.timezone.utc)-datetime.datetime.fromisoformat(load(R/'task_start.json')['UTC'])).total_seconds();projected=fit_s*72*2+1800;ok=projected<43200 and elapsed+projected<72*3600;save(R/'first_fit_calibration.json',{'UTC':stamp(),'first_fit_in_72':True,'fit_s':fit_s,'projected_GPU_upper_s_including_validation_and_100percent_reserve_plus1800s_evaluation':projected,'project_elapsed_s':elapsed,'passes':ok});assert ok,'STOP budget gate first fit'
   del m,opt,ck,tr.z,va.z;gc.collect();torch.cuda.empty_cache();tr=Bank('train',seed,d);va=Bank('validation',seed,d)
assert len(ledger)==72;save(R/'training_complete.json',{'UTC':stamp(),'fits':72,'all_success':True,'test_never_opened':not (R/'test_opened.json').exists(),'wall_s':time.perf_counter()-start});print('ALL72_TRAINED_TEST_SEALED',flush=True)
