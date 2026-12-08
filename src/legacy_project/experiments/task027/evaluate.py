from core27 import *
T=time.perf_counter();frozen=load(R/'all_training_and_selection_frozen.json');assert (R/'moment_selection_frozen.json').exists()
for q in frozen['all_checkpoints']:assert sha(P/q['path']/'best.pt')==q['checkpoint_SHA256']
prepare(True);rows=[];diagnostics=[];hyp=[];cache={}
def boot(delta,base,H):
 n=len(delta);bl=8 if H==96 else 12;rng=np.random.default_rng(260027);ix=(rng.integers(n-bl+1,size=(200,int(np.ceil(n/bl)),1))+np.arange(bl)[None,None,:]).reshape(200,-1)[:,:n];return np.quantile(delta[ix].mean(1),[.025,.975]),np.quantile(delta[ix].mean(1)/base[ix].mean(1),[.025,.975])
@torch.inference_mode()
def normalized(m,x,mu,sd):
 out=[]
 for j in range(0,len(x),128):
  z=(torch.as_tensor(x[j:j+128],device='cuda')-torch.as_tensor(mu[j:j+128],device='cuda'))/torch.as_tensor(sd[j:j+128],device='cuda');q=m.base(z) if m.kind=='DLinear' else m.base(z.transpose(1,2)).transpose(1,2);out.append(q.cpu().numpy())
 return np.concatenate(out)
for bone,H in load(R/'protocol.json')['tasks']+[['CoIFNet',96],['CoIFNet',192]]:
 selected=None if bone=='CoIFNet' else next(q['chosen_kappa'] for q in frozen['selection'] if q['backbone']==bone and q['H']==H)
 methods=['native'] if bone=='CoIFNet' else list(dict.fromkeys(['M0','M1','M2','M3','M4_0',f'M4_{selected}']))
 for seed in [2301,2302,2303]:
  if (H,seed) not in cache:cache[H,seed]=bank(H,seed,'test')
  v=cache[H,seed];Y=v['targets'].astype(np.float64)
  for method in methods:
   u=R/'runs'/bone/str(H)/str(seed)/method;ck=torch.load(u/'best.pt',map_location='cuda',weights_only=True);m=model(bone,H,method);m.load_state_dict(ck['model']);m.eval();out=R/'scores'/bone/str(H)/str(seed)/method;out.mkdir(parents=True,exist_ok=True);payload={'origins':v['origins'],'y_true_PRIVATE':v['targets']};rr=[]
   for k,cond in enumerate(CONDS):
    p=forecast(m,bone,v,k);payload[f'prediction_{k}']=p;err=p.astype(np.float64)-Y;r={'backbone':bone,'H':H,'seed':seed,'method':method,'condition':cond,'MSE':float(np.mean(err**2)),'MAE':float(np.mean(abs(err))),'origins':len(Y),'channels':7};rows.append(r);rr.append(r)
   np.savez_compressed(out/'predictions_PRIVATE.npz',**payload);save(out/'metrics.json',rr)
   if bone!='CoIFNet' and method in ['M2','M3',f'M4_{selected}']:
    x=v['x5'];mask=v['m5'];mu0,s0=model_statistics(m,v['clean'],np.ones_like(mask),'cuda');mu1,s1=model_statistics(m,x,mask,'cuda');q0=normalized(m,x,mu0,s0);q1=normalized(m,x,mu1,s1);p00=q0*s0+mu0;p11=q1*s1+mu1;pm=predict(m,x,mask,'cuda',stats=(mu1,s0));ps=predict(m,x,mask,'cuda',stats=(mu0,s1));assert np.allclose(p11,p,atol=1e-5);L0=(Y-p00)**2;L1=(Y-p11)**2;lm=(Y-pm)**2-L0;ls=(Y-ps)**2-L0;inter=L1-L0-lm-ls;dm=mu1.astype(np.float64)-mu0;ds=s1.astype(np.float64)-s0;dq=q1.astype(np.float64)-q0;A=s0*dq;B=ds*q0+dm;C=ds*dq;dp=s1*q1.astype(np.float64)+mu1-s0*q0.astype(np.float64)-mu0;dual=float(np.max(abs(dp-A-B-C)));assert dual<1e-9;ci,rci=boot((L1-L0).mean((1,2)),L0.mean((1,2)),H);d={'backbone':bone,'H':H,'seed':seed,'method':method,'condition':'late','actual_MSE':float(L1.mean()),'reference_MSE_OFFLINE':float(L0.mean()),'extra_MSE':float((L1-L0).mean()),'relative_extra_MSE':float((L1-L0).mean()/L0.mean()),'extra_CI_low':ci[0],'extra_CI_high':ci[1],'relative_CI_low':rci[0],'relative_CI_high':rci[1],'mean_only_extra':float(lm.mean()),'scale_only_extra':float(ls.mean()),'interaction_extra':float(inter.mean()),'dual_identity_max_abs':dual}
    raw={'q0_OFFLINE':q0,'q1':q1,'mu0_OFFLINE':mu0,'mu1':mu1,'s0_OFFLINE':s0,'s1':s1,'p00_OFFLINE':p00,'p11':p11,'p_mean_only_OFFLINE':pm,'p_scale_only_OFFLINE':ps,'A':A,'B':B,'C':C,'delta_p':dp,'mean_loss':lm,'scale_loss':ls,'interaction_loss':inter,'origins':v['origins']}
    if bone=='DLinear':
     M=np.zeros((96,96))
     for i in range(96):
      for j in range(-12,13):M[i,np.clip(i+j,0,95)]+=1/25
     cp=ck['model'];ws=cp['base.Linear_Seasonal.weight'].cpu().numpy().astype(np.float64);wt=cp['base.Linear_Trend.weight'].cpu().numpy().astype(np.float64);bias=(cp['base.Linear_Seasonal.bias']+cp['base.Linear_Trend.bias']).cpu().numpy().astype(np.float64);W=ws@(np.eye(96)-M)+wt@M;c=1-W.sum(1);analytic=dm*c[None,:,None]+ds*bias[None,:,None];e0=Y-p00;G=np.array([[np.dot(c,c),np.dot(c,bias)],[np.dot(c,bias),np.dot(bias,bias)]]);quad=float(np.mean(dm**2*G[0,0]/H+2*dm*ds*G[0,1]/H+ds**2*G[1,1]/H));cross=float(-2*np.mean(e0*analytic));d.update({'affine_displacement_max_abs':float(np.max(abs(analytic-(p11.astype(np.float64)-p00)))),'Gram_G_raw':G,'Gram_G_per_H':G/H,'sensitivity_weighted_displacement_MSE':quad,'original_error_interaction':cross,'weighted_loss_prediction':quad+cross,'weighted_loss_identity_error':abs(quad+cross-d['extra_MSE'])});assert d['affine_displacement_max_abs']<1e-4 and d['weighted_loss_identity_error']<1e-5;raw.update(W=W,b=bias,c=c,G=G,G_per_H=G/H)
    np.savez_compressed(out/'late_mechanism_PRIVATE.npz',**raw);diagnostics.append(d)
   print('SCORED',bone,H,seed,method,flush=True)
   del m,ck;torch.cuda.empty_cache()
for bone,H in load(R/'protocol.json')['tasks']:
 chosen=next(q['chosen_kappa'] for q in frozen['selection'] if q['backbone']==bone and q['H']==H);effects=[]
 for seed in [2301,2302,2303]:
  d=next(d for d in diagnostics if d['backbone']==bone and d['H']==H and d['seed']==seed and d['method']=='M2');u=R/'scores'/bone/str(H)/str(seed);a=np.load(u/f'M4_{chosen}'/'predictions_PRIVATE.npz');b=np.load(u/'M4_0'/'predictions_PRIVATE.npz');Y=a['y_true_PRIVATE'].astype(np.float64);la=np.stack([((a[f'prediction_{k}'].astype(np.float64)-Y)**2).mean((1,2)) for k in range(6)]);lb=np.stack([((b[f'prediction_{k}'].astype(np.float64)-Y)**2).mean((1,2)) for k in range(6)]);gain=float((lb.mean()-la.mean())/lb.mean());clean=float((la[0].mean()-lb[0].mean())/lb[0].mean());ci,rci=boot((la-lb).mean(0),lb.mean(0),H);effects.append({'seed':seed,'H1_relative_extra':d['relative_extra_MSE'],'H1_absolute_extra':d['extra_MSE'],'H1_CI_low':d['extra_CI_low'],'H1_CI_high':d['extra_CI_high'],'H2_relative_gain':gain,'H2_clean_degradation':clean,'H2_difference_CI_low':ci[0],'H2_difference_CI_high':ci[1],'H2_relative_difference_CI_low':rci[0],'H2_relative_difference_CI_high':rci[1]})
 hyp.append({'backbone':bone,'H':H,'role':'PRIMARY' if bone=='DLinear' and H==96 else 'SECONDARY','selected_kappa':chosen,'H1_seeds_above2percent':sum(e['H1_relative_extra']>.02 for e in effects),'H1_pass':sum(e['H1_relative_extra']>.02 for e in effects)>=2,'H2_seeds_above2percent':sum(e['H2_relative_gain']>.02 for e in effects),'mean_clean_degradation':float(np.mean([e['H2_clean_degradation'] for e in effects])),'H2_pass':chosen!=0 and sum(e['H2_relative_gain']>.02 for e in effects)>=2 and np.mean([e['H2_clean_degradation'] for e in effects])<=.02,'seed_effects':effects})
save(R/'test_results.json',rows);save(R/'mechanism_results.json',diagnostics);save(R/'hypotheses.json',hyp);save(R/'test_scoring_complete.json',{'UTC':stamp(),'cells':len(rows),'single_test_phase':True,'no_test_driven_retraining':True});b=load(R/'budget.json');b['CPU_diagnostic_s']+=time.perf_counter()-T;save(R/'budget.json',b);print('UNIFIED_TEST_COMPLETE',len(rows),hyp,flush=True)
