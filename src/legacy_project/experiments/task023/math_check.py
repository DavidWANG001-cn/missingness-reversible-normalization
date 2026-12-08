from core import *
start=time.perf_counter();rng=np.random.default_rng(2301);rows=[];eps=EPS
def statistics(x):return x.mean(),np.sqrt(x.var()+eps)
def norm(x):mu,s=statistics(x);return (x-mu)/s
for label,scale in [('high_variance',3.),('low_variance',1e-4)]:
 x=rng.normal(size=12)*scale+1.7;mu,s=statistics(x);c=x-mu;J=(np.eye(len(x))-np.ones((len(x),len(x)))/len(x))/s-np.outer(c,c)/(len(x)*s**3);step=1e-6 if scale>1 else 1e-8;fd=np.column_stack([(norm(x+np.eye(len(x))[j]*step)-norm(x-np.eye(len(x))[j]*step))/(2*step) for j in range(len(x))]);assert np.allclose(J,fd,atol=2e-5,rtol=2e-4)
 t=torch.tensor(x,dtype=torch.float64,requires_grad=True);aut=torch.autograd.functional.jacobian(lambda v:(v-v.mean())/torch.sqrt(v.var(unbiased=False)+eps),t).numpy();det=torch.autograd.functional.jacobian(lambda v:(v-v.mean().detach())/torch.sqrt(v.var(unbiased=False)+eps).detach(),t).numpy();assert np.max(abs(J-aut))<1e-9;assert np.max(abs(det-np.eye(len(x))/s))<1e-9
 for perturb,nidx in [('single_point',1),('equal_count_block',3),('equal_count_points',3)]:
  ids=np.arange(nidx) if perturb!='equal_count_points' else np.array([0,4,8]);y=x.copy();y[ids]+=.2;changed=np.setdiff1d(np.arange(len(x)),ids);rows.append({'case':label+'_'+perturb,'Jacobian_fd_max_abs':float(np.max(abs(J-fd))),'Jacobian_autograd_max_abs':float(np.max(abs(J-aut))),'detached_autograd_max_abs_vs_I_over_scale':float(np.max(abs(det-np.eye(len(x))/s))),'observed_repr_max_abs':float(np.max(abs(norm(y)[changed]-norm(x)[changed]))),'same_hidden_count':nidx})
cancellations=[]
x=rng.normal(size=12);mu,s=statistics(x);W=rng.normal(size=(5,12));W=W-W.mean(1,keepdims=True)+1/12
for name,weight,bias,gamma,beta,nonlin in [('S4_unit_rows_no_bias',W,np.zeros(5),1.,0.,False),('S5_bias',W,np.ones(5)*.4,1.,0.,False),('row_sum_not_one',W*.7,np.zeros(5),1.,0.,False),('nontrivial_affine',W*.7,np.ones(5)*.4,1.7,-.3,False),('S6_nonlinear',W,np.zeros(5),1.,0.,True)]:
 def forward(v,mean,std):
  zz=gamma*(v-mean)/std+beta;p=weight@zz+bias
  if nonlin:p=np.tanh(p)
  return (p-beta)/(gamma+eps**2 if name=='nontrivial_affine' else gamma)*std+mean
 p=forward(x,mu,s)
 if not nonlin:
  den=gamma+eps**2 if name=='nontrivial_affine' else gamma;q=gamma/den;analytic=q*(weight@x)+s/den*(beta*(weight.sum(1)-1)+bias)+mu*(1-q*weight.sum(1));assert np.max(abs(p-analytic))<1e-9
 else:analytic=None
 delta=forward(x,mu+.4,s*1.5)-p
 if name=='S4_unit_rows_no_bias':assert np.max(abs(delta))<1e-9
 cancellations.append({'case':name,'formula_max_abs':None if analytic is None else float(np.max(abs(p-analytic))),'statistics_only_prediction_shift_max_abs':float(np.max(abs(delta))),'cancellation_expected':name=='S4_unit_rows_no_bias'})
# Actual reviewed official modules: safe standalone nn definitions only, MIT license checked.
sp=importlib.util.spec_from_file_location('official_task023_revon',R/'literature/core_CoIFNet_model_RevON.py');mod=importlib.util.module_from_spec(sp);sp.loader.exec_module(mod);official=mod.RevON(2,affine=False).double();xx=torch.tensor([[[1.,4.],[2.,0.],[0.,7.],[5.,0.]]],dtype=torch.float64);mask=xx!=0;v=official(xx,'norm',mask);n=mask.sum(1,keepdim=True);m=xx.sum(1,keepdim=True)/(n+eps);ss=torch.sqrt((((xx-m)**2)*mask).sum(1,keepdim=True)/(n+eps)+eps);assert torch.allclose(v,(xx-m)/ss*mask,atol=1e-12)
f=Forecast('DLinear',2,'N2',[.1,.1]).double();m2,s2=f.statistics(xx,mask);assert torch.allclose(m,m2,atol=1e-12) and torch.allclose(ss,s2,atol=1e-12);supports=[]
for label,n in [('S7_one',1),('S8_none',0)]:
 mask=torch.zeros_like(xx,dtype=torch.bool);mask[:,:n]=True;m2,s2=f.statistics(xx,mask);assert torch.equal(m2,torch.zeros_like(m2)) and torch.equal(s2,torch.ones_like(s2));supports.append({'case':label,'mean':m2.tolist(),'scale':s2.tolist(),'train_fallback':True})
# Task015 operator relation independently checked without old model inference.
old=load(P/'results/task015/dlinear_affine_equivalence_audit.json');assert old['passed'];bb=f.base;eye=torch.eye(96,dtype=torch.float64).reshape(96,96,1);zero=torch.zeros(1,96,1,dtype=torch.float64)
with torch.inference_mode():b0=bb(zero)[0,:,0].numpy();wa=(bb(eye)[:,:,0].numpy()-b0).T;x2=rng.normal(size=(3,96,1));direct=bb(torch.tensor(x2)).numpy();expected=(x2[:,:,0]@wa.T+b0)[:,:,None];derr=float(np.max(abs(direct-expected)));assert derr<1e-9
save(O/'synthetic_math_validation.json',{'passed':True,'cases':rows,'cancellations':cancellations,'low_support':supports,'actual_RevON_supported_statistics_matched':True,'official_RevON_normalized_mask_behavior_verified':True,'main_N2_adaptation':'same observed statistics incl count+epsilon; preserve filled values through backbone to isolate statistics; no output masking, affineFalse; low support train fallback','actual_training_detach_grad_is_not_total_forward_derivative':True,'DLinear_affine_max_abs':derr,'Task015_archived_affine_audit_passed':old['passed'],'loss_identity':'verified in saved-real diagnostics before report; displacement alone is not harm','float64':True,'elapsed_s':time.perf_counter()-start,'tolerances':load(R/'entry_protocol.json')['frozen_math_tolerance']});b=load(R/'budget.json');b['CPU_math_mechanism_wall_s']+=time.perf_counter()-start;save(R/'budget.json',b);print('MATH_PASS',derr)
