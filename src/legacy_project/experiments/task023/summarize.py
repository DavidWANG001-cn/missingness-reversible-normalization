import time
START=time.perf_counter()
from common import *
from collections import defaultdict
F=load(R/'forecast_rows.json');D=load(R/'decomposition_rows.json');T=load(R/'training_trajectory_rows.json');groups=defaultdict(list);dg=defaultdict(list)
for q in F:
 if q['condition']!='clean':groups[(q['dataset'],q['backbone'],q['seed'],q['normalization'])].append(q)
for q in D:dg[(q['dataset'],q['backbone'],q['seed'],q['normalization'])].append(q)
seedrows=[]
for key,rows in sorted(groups.items()):
 dd=dg[key];seedrows.append(dict(zip(['dataset','backbone','seed','normalization'],key))|{'corrupted_cell_count':len(rows),'mean_corrupted_MSE':float(np.mean([q['MSE'] for q in rows])),'mean_corrupted_MAE':float(np.mean([q['MAE'] for q in rows])),'mean_P10_OFFLINE_MSE':float(np.mean([q['P10_OFFLINE_MSE'] for q in dd])),'mean_statistic_path_extra_MSE':float(np.mean([q['statistic_path_extra_MSE'] for q in dd])),'relative_statistic_path_extra_MSE':float(np.mean([q['statistic_path_extra_MSE'] for q in dd])/np.mean([q['P10_OFFLINE_MSE'] for q in dd])),'mean_observed_representation_RMSE':float(np.mean([q['observed_representation_RMSE'] for q in load(R/'representation_rows.json') if (q['dataset'],q['backbone'],q['seed'],q['normalization'])==key]))})
aggregate=[]
for ds in ['ETTh1','Weather']:
 for bone in ['DLinear','PatchTST']:
  for n in ['N0','N1','N2','N3']:
   rows=[q for q in seedrows if (q['dataset'],q['backbone'],q['normalization'])==(ds,bone,n)];values=[q['mean_corrupted_MSE'] for q in rows];rel=[q['relative_statistic_path_extra_MSE'] for q in rows];clean=[q['MSE'] for q in F if q['dataset']==ds and q['backbone']==bone and q['normalization']==n and q['condition']=='clean' and q['imputer']=='mean'];aggregate.append({'dataset':ds,'backbone':bone,'normalization':n,'seeds':3,'corrupted_MSE_mean':float(np.mean(values)),'corrupted_MSE_sample_std':float(np.std(values,ddof=1)),'clean_MSE_mean':float(np.mean(clean)),'statistics_path_relative_extra_mean':float(np.mean(rel)),'statistics_path_relative_extra_by_seed':rel,'seeds_exceed_2percent_extra':sum(q>=.02 for q in rel),'mean_representation_RMSE':float(np.mean([q['mean_observed_representation_RMSE'] for q in rows]))})
comparisons=[]
for ds in ['ETTh1','Weather']:
 for bone in ['DLinear','PatchTST']:
  for before,after in [('N1','N2'),('N2','N3'),('N1','N3')]:
   gains=[]
   for seed in [2301,2302,2303]:
    a=next(q for q in seedrows if (q['dataset'],q['backbone'],q['seed'],q['normalization'])==(ds,bone,seed,before));b=next(q for q in seedrows if (q['dataset'],q['backbone'],q['seed'],q['normalization'])==(ds,bone,seed,after));gains.append((a['mean_corrupted_MSE']-b['mean_corrupted_MSE'])/a['mean_corrupted_MSE'])
   comparisons.append({'dataset':ds,'backbone':bone,'before':before,'after':after,'relative_MSE_improvement_after_mean':float(np.mean(gains)),'paired_relative_improvement_by_seed':gains,'positive_seed_count':sum(x>0 for x in gains),'seeds_at_least2percent_improvement':sum(x>=.02 for x in gains),'interpretation':'separately trained paired variants; not a fixed-weight causal effect;3seeds also pair historic mask-bank changes'})
convergence=[]
for p in sorted((R/'runs').glob('*/*/*/*/result.json')):
 r=load(p);es=load(p.parent/'epochs.json');last=es[-5:];slope=(last[0]['validation_MSE']-last[-1]['validation_MSE'])/last[0]['validation_MSE'] if len(last)>1 else None;convergence.append({k:r[k] for k in ['dataset','backbone','seed','normalization','epochs','best_epoch','best_validation_MSE','stop_reason','maximum_epoch_reached','optimizer_steps','fit_s','CPU_peak_RSS_MiB_sampled_batch_boundary','GPU_peak_allocated_MiB','GPU_peak_reserved_MiB','parameters','batch_size']}|{'validation_relative_improvement_last5':slope,'last_training_MSE':es[-1]['training_MSE'],'last_validation_MSE':es[-1]['validation_MSE'],'max_gradient_norm_before_clipping':max(q['gradient_norm_max_before_clip'] for q in es),'total_clipped_steps':sum(q['clipped_steps'] for q in es),'not_convergence_proof':'max epoch alone is neither convergence nor non-convergence; report trajectories and comparable validation rule'})
recurrence={}
for bone in ['DLinear','PatchTST']:
 for n in ['N1','N2','N3']:
  q=[r for r in aggregate if r['backbone']==bone and r['normalization']==n];recurrence[bone+'_'+n]={'each_dataset_seeds_at_least2percent_extra':{r['dataset']:r['seeds_exceed_2percent_extra'] for r in q},'both_datasets_2_of3':all(r['seeds_exceed_2percent_extra']>=2 for r in q)}
save(R/'seed_summary_rows.json',seedrows);save(R/'aggregate_rows.json',aggregate);save(R/'ordinary_control_comparison_rows.json',comparisons);save(R/'convergence_rows.json',convergence);save(R/'recurrence_screen.json',{'threshold_relative_MSE':.02,'aggregation':'equal8corrupted cells first, per-seed ratio of mean extra loss to mean P10 loss; then recurrence by2datasets','groups':recurrence,'no_posthoc_condition_or_scale_selection':True,'threshold_not_significance':True})
print('AGGREGATE',json.dumps(aggregate,ensure_ascii=False));print('RECURRENCE',json.dumps(recurrence));print('CONTROL',json.dumps(comparisons));print('MAX_EPOCHS',sum(q['maximum_epoch_reached'] for q in convergence),'of',len(convergence));b=load(R/'budget.json');elapsed=time.perf_counter()-START;b['CPU_math_mechanism_wall_s']+=elapsed;b['events'].append({'type':'descriptive_summary','wall_s':elapsed,'fits':0});save(R/'budget.json',b)
