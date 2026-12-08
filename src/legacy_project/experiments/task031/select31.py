from core31 import *
assert (R/'training_complete.json').exists() and not (R/'test_opened.json').exists();T=time.perf_counter();selections=[];records=[]
for d in RATES:
 risks=[]
 for kap in [0,8,32,96]:
  errors=[];m=Model(f'M4_{kap}').cuda();m.eval()
  with torch.inference_mode():
   for seed in SEEDS:
    bank=Bank('validation',seed,d)
    for cond in range(6):
     total=0.;num=0
     for j in range(0,len(bank.origins),BATCH):
      x,mask,_,clean=bank.batch(np.arange(j,min(j+BATCH,len(bank.origins))),cond,targets=False);mu,sd=m.statistics(x,mask);fullmu=clean.mean(1,keepdim=True);fullsd=torch.sqrt(clean.var(1,unbiased=False,keepdim=True)+EPS);e=(mu.double()-fullmu.double()).square()+(sd.double()-fullsd.double()).square();total+=float(e.sum());num+=e.numel()
     errors.append(total/num)
  risks.append({'kappa':kap,'equal6_equal3_validation_moment_risk':float(np.mean(errors))});del m;torch.cuda.empty_cache()
 vals=[]
 for method in METHODS:
  rr=[load(R/'runs'/str(d)/str(seed)/method/'result.json') for seed in SEEDS];records.extend(rr);vals.append({'method':method,'validation_MSE':float(np.mean([r['validation_MSE'] for r in rr])),'perseed':[{'seed':r['seed'],'MSE':r['validation_MSE'],'six_cells':r['best_validation_cells'],'best_epoch':r['best_epoch'],'checkpoint_SHA256':r['checkpoint_SHA256']} for r in rr]})
 moment=min(risks,key=lambda x:(x['equal6_equal3_validation_moment_risk'],x['kappa']))['kappa'];forecast=int(min([r for r in vals if r['method'].startswith('M4')],key=lambda x:(x['validation_MSE'],int(x['method'].split('_')[1])))['method'].split('_')[1]);allowed=list(dict.fromkeys(['M0','M1','M2','M3','M4_0',f'M4_{moment}',f'M4_{forecast}']));order={m:i for i,m in enumerate(METHODS)};global_method=min([r for r in vals if r['method'] in allowed],key=lambda x:(x['validation_MSE'],order[x['method']]))['method'];selections.append({'deleted_count':d,'M4_Moment_kappa':moment,'M4_Forecast_kappa':forecast,'global_selected_method':global_method,'deployment_checkpoint_methods':allowed,'all_moment_candidates':risks,'all_forecast_validation_candidates':vals,'tie_rule':'exacttie ascendingk; global M0,M1,M2,M3 then ascendingk','test_opened':False})
save(R/'selection_frozen.json',{'UTC':stamp(),'selection':selections,'records':records,'wall_s':time.perf_counter()-T,'uses_model_base_forward':False,'model_statistics_only':True,'test_never_opened':True});b=load(R/'budget.json');b['GPU_wall_upper_s']+=time.perf_counter()-T;save(R/'budget.json',b);print('ALL_CHOICES_FROZEN',[(x['deleted_count'],x['M4_Moment_kappa'],x['M4_Forecast_kappa'],x['global_selected_method']) for x in selections],flush=True)
