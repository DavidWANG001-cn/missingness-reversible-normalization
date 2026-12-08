import time
START=time.perf_counter()
from core import *
from collections import defaultdict
def module(name,file):
 sp=importlib.util.spec_from_file_location(name,R/'literature'/file);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m
RevIN=module('task023_actual_revin','core_RevIN_RevIN.py').RevIN;RevON=module('task023_actual_revon','core_CoIFNet_model_RevON.py').RevON
rng=np.random.default_rng(2301);x=torch.tensor(rng.normal(size=(2,12,1)),dtype=torch.float64);reference=RevIN(1,affine=False).double();z=reference(x,'norm');mu=x.mean(1,keepdim=True);sd=torch.sqrt(x.var(1,unbiased=False,keepdim=True)+EPS);assert torch.equal(z,(x-mu)/sd)
graph=torch.autograd.functional.jacobian(lambda v:reference(v,'norm'),x);expected=torch.zeros_like(graph)
for b in range(2):
 for t in range(12):expected[b,t,0,b,t,0]=1/sd[b,0,0]
assert torch.max(abs(graph-expected))<1e-12
affine=RevIN(1,affine=True).double()
with torch.no_grad():affine.affine_weight.fill_(1.7);affine.affine_bias.fill_(-.3)
zz=affine(x,'norm');W=torch.tensor(rng.normal(size=(5,12)),dtype=torch.float64);bb=torch.tensor(rng.normal(size=5),dtype=torch.float64);p=(zz[:,:,0]@W.T+bb)[:,:,None];actual=affine(p,'denorm');gamma=1.7;beta=-.3;den=gamma+EPS**2;q=gamma/den;analytic=q*(x[:,:,0]@W.T)[:,:,None]+sd/den*(beta*(W.sum(1)-1)+bb)[None,:,None]+mu*(1-q*W.sum(1))[None,:,None];assert torch.max(abs(actual-analytic))<1e-12
low=[]
for n in [0,1]:
 xx=torch.zeros(1,12,1,dtype=torch.float64);mm=torch.zeros_like(xx);mm[:,:n]=1;xx[:,:n]=2.;rev=RevON(1,affine=False).double();rev(xx,'norm',mm);low.append({'observations':n,'official_mean':float(rev.mean),'official_scale':float(rev.stdev),'task023_fallback_mean':0.,'task023_fallback_scale':1.,'explicit_adaptation':True})
save(R/'actual_implementation_validation.json',{'passed':True,'official_RevIN_forward_matches':True,'official_RevIN_detached_graph_max_abs':float(torch.max(abs(graph-expected))),'official_RevIN_nontrivial_affine_inverse_formula_max_abs':float(torch.max(abs(actual-analytic))),'RevON_low_support_original_and_adapter':low,'paper_printed_variance_note':'CoIFNetv2 PDFp4Eq2 prints mask-minus-mean squared; current official code uses value-minus-mean. Implementation follows reviewed code, not silent equation substitution','official_RevIN_and_RevON_modules_executed_only_for_math_checks':True,'full_CoIFNet_executed':False})
# Complete predeclared secondary condition screen, no posthoc winner selection.
rows=load(R/'decomposition_rows.json');screens=[]
for bone in ['DLinear','PatchTST']:
 for norm in ['N1','N2','N3']:
  for cond in CONDITIONS[1:]:
   for imp in IMPUTERS:
    counts={ds:sum(q['statistic_path_relative_extra_MSE']>=.02 for q in rows if q['dataset']==ds and q['backbone']==bone and q['normalization']==norm and q['condition']==cond and q['imputer']==imp) for ds in ['ETTh1','Weather']};screens.append({'backbone':bone,'normalization':norm,'condition':cond,'imputer':imp,'counts_by_source':counts,'both_sources_2_of3':all(x>=2 for x in counts.values()),'secondary_descriptive_not_replacement_for_pooled_screen':True})
save(R/'secondary_condition_screen.json',screens)
maskrows=[]
for ds in ['ETTh1','Weather']:
 a=np.load(R/'data'/ds/'prepared.npz');o=a['exploration_origins']
 for seed in [2301,2302,2303]:
  masks=np.load(R/'data'/ds/f'masks_{seed}.npz')
  for cond in CONDITIONS:
   M=masks[cond];window=np.stack([M[t-96:t] for t in o]);maskrows.append({'dataset':ds,'seed':seed,'condition':cond,'window_channel_units':len(o)*window.shape[2],'actual_window_missing_fraction_mean':float(window.mean()),'per_window_channel_fraction_min':float(window.mean(1).min()),'per_window_channel_fraction_max':float(window.mean(1).max()),'match_is_original_axis_not_each_window':True})
save(R/'actual_missingness_rows.json',maskrows);elapsed=time.perf_counter()-START;b=load(R/'budget.json');b['CPU_math_mechanism_wall_s']+=elapsed;b['events'].append({'type':'actual_normalizer_code_and_secondary_screen_checks','wall_s':elapsed,'fits':0});save(R/'budget.json',b);print('ACTUAL_IMPLEMENTATIONS_CHECKED',len(screens),'secondary recurring',[q for q in screens if q['both_sources_2_of3']])
