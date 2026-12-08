from engine import *
import collections,csv
def aggregate(rows,keys,vals):
 out=collections.defaultdict(list)
 for r in rows:out[tuple(r[k] for k in keys)].append(r)
 return [{**dict(zip(keys,k)),**{v:float(np.mean([x[v] for x in rr])) for v in vals},'n_training_seeds':len(rr)} for k,rr in out.items()]
def main():
 rows=read(O/'all_metrics.json');assert len(rows)==480
 summary=aggregate(rows,['dataset','condition','imputer','feedback','method'],['MSE','MAE','RMSE','P90_abs','P95_abs','relative_MSE_reduction']);inter=[]
 groups=collections.defaultdict(dict)
 for r in rows:groups[r['dataset'],r['seed'],r['condition'],r['imputer']][r['method']]=r
 for key,g in groups.items():
  a,b,c,d,n=[g[k]['MSE'] for k in ['A','B','C','D','N']];inter.append(dict(dataset=key[0],seed=key[1],condition=key[2],imputer=key[3],E_A=a,E_B=b,E_C=c,E_D=d,E_N=n,D_minus_N=d-n,D_minus_B=d-b,D_minus_C=d-c,I=b+c-a-d,quality_given_residual_gain=c-d,residual_given_quality_gain=b-d,D_better_B_and_C=bool(d<b and d<c),D_better_N=bool(d<n)))
 ims=aggregate(inter,['dataset','condition','imputer'],['I','quality_given_residual_gain','residual_given_quality_gain','D_minus_N','D_minus_B','D_minus_C','D_better_B_and_C','D_better_N'])
 gate=[]
 for ds in CFG['datasets']:
  rr=[x for x in ims if x['dataset']==ds];conditions=[x for x in rr if x['condition']!='clean' and x['D_better_B_and_C']>=2/3-1e-8 and x['I']>0];f=float(np.mean([x['D_better_N']>=2/3-1e-8 for x in rr]));gate.append(dict(dataset=ds,qualifying_corrupted_cells=[dict(condition=x['condition'],imputer=x['imputer']) for x in conditions],fraction_cells_D_better_N_2of3=f,passed=bool(conditions) and f>=.5))
 decision=dict(primary_gate_passed=all(x['passed'] for x in gate),sources=gate,practical_threshold_status='not established',novelty_confirmed=False)
 save(O/'screening_gate.json',decision);save(O/'summary.json',summary);save(O/'interaction_by_seed.json',inter);save(O/'interaction_summary.json',ims)
 diagnostics=[];details=[]
 for folder in (E/'streams').iterdir():
  if (folder/'diagnostics.json').exists():diagnostics.extend(read(folder/'diagnostics.json'));details.extend(read(folder/'details.json'))
 csvrows(O/'all_diagnostics.csv',diagnostics);csvrows(O/'all_lead_variable_quality_metrics.csv',details)
 dsdiag=aggregate_diag(diagnostics)
 boundary=[]
 for ds in CFG['datasets']:
  for imp in ['mean','ffill']:
   for method in ['N','A','B','C','D','historical_mean','EWMA','RLS']:
    ss=[r for r in summary if r['dataset']==ds and r['imputer']==imp and r['method']==method];raw=[r for r in rows if r['dataset']==ds and r['imputer']==imp and r['method']==method];worst=max(ss,key=lambda x:x['MSE']);boundary.append(dict(dataset=ds,imputer=imp,method=method,worst_condition=worst['condition'],worst_MSE=worst['MSE'],degraded_fraction=float(np.mean([r['relative_MSE_reduction']<0 for r in raw])),clean_relative_MSE_reduction=next(r['relative_MSE_reduction'] for r in ss if r['condition']=='clean')))
 timeaudit=read(L/'ridge_training_time_audit.json') if (L/'ridge_training_time_audit.json').exists() else [];timemap={(r['stream'],r['method']):r['end_to_end_cpu_fit_seconds'] for r in timeaudit}
 eff=read(O/'all_efficiency.json')
 for r in eff:
  stream=f"{r['dataset']}_{r['seed']}_{r['condition']}_{r['imputer']}_{r['feedback']}";r['D_full_fit_seconds']=timemap.get((stream,'D'));r['total_parameters_base_plus_D']=18624+17;r['trainable_corrector_parameters']=17;r['fit_scope']='full CPU fit/validation/materialization timing audit; base fit separate'
 save(O/'efficiency_audited.json',eff)
 def tab(rr):return dict(fields=list(dict.fromkeys(k for r in rr for k in r)),rows=rr)
 inventory=read(O/'dataset_inventory.json');ret=read(L/'retrieval.json');new=next(x for x in ret if 'ETTm2.csv' in x['file']);reserved=dict(dataset='ETTm2',source=new['url'],raw_sha256=new['sha256'],status='downloaded and reserved; no model results inspected',license='official repository CC BY-ND4.0; local research copy, no redistribution of modified data claimed',future_splits=[34560,46080,57600],variables=7)
 inventory.append(reserved)
 inventory[0]['source_url']='https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv'
 inventory[1]['source_url']='https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/2b66e59ee19dac8f6f19fb5d4997f289fdfea357/weather/weather.csv'
 for r in inventory:
  if r['dataset'] in CFG['datasets']:
   r['sample_interval_minutes']=r['sample_interval_ns']/60000000000
   folder=E/'streams'/f"{r['dataset']}_2027_clean_mean_trusted";a=np.load(folder/'base_stream.npz');r['actual_role_window_counts']={str(k):int(v) for k,v in zip(*np.unique(a['role'],return_counts=True))}
 for r in inventory:
  if r['dataset']=='ETTh1':r['license']='official ETT repository CC BY-ND4.0; reuse Task004 source'
  if r['dataset']=='Weather':r['license']='reuse Task005 mirror provenance; upstream separate license not independently established, limitation retained'
 scope=[dict(item='PatchTST extension',status='not executed; primary gate failed',reason='predeclared descriptive joint-value gate; no forced expansion'),dict(item='Delayed/missing feedback',status='unit-tested only; benchmark not executed; primary gate failed',reason='definition and hidden/future label poison tests exist; no unrun performance filled'),dict(item='Spikes/drift',status='not executed',reason='initial A/B/C-only minimum'),dict(item='WISDM continuous forecasting',status='not executed',reason='no justified regular continuous forecasting/session protocol; HAR scores not mixed'),dict(item='Independent24-step base model',status='not executed',reason='only 96→96; lead24 is component diagnostic'),dict(item='ETTm2 confirmation',status='reserved not scored',reason='no development on new test labels')]
 books={
 'dataset_inventory':{'Sources':tab(inventory),'Scope':tab(scope)},
 'baseline_forecasting_results':{'Baseline summary':tab([r for r in summary if r['method']=='N']),'Seed results':tab([r for r in rows if r['method']=='N'])},
 'quality_residual_coupling_analysis':{'Conditional gains':tab(ims),'Residual diagnostics':tab(dsdiag)},
 'correction_ablation_results':{'Ablation summary':tab(summary),'Seed results':tab(rows),'COSA core adapted':tab(read(O/'cosa_core_results.json'))},
 'interaction_effect_analysis':{'Interaction summary':tab(ims),'Seed interactions':tab(inter)},
 'robustness_boundary_analysis':{'Boundaries':tab(boundary),'Not executed':tab(scope)},
 'efficiency_benchmark':{'Pipeline timing':tab(eff),'Base training':tab(read(L/'base_training.json')),'Ridge timing audit':tab(timeaudit)}
 }
 save(O/'workbook_data.json',books);print(json.dumps(decision,ensure_ascii=False,indent=2));print('boundaries D',[x for x in boundary if x['method']=='D']);print('mean D/C',[(ds,float(np.mean([x['quality_given_residual_gain'] for x in ims if x['dataset']==ds]))) for ds in CFG['datasets']])
def csvrows(p,rows):
 with p.open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def aggregate_diag(rows):
 keys=['dataset','condition','imputer','feedback','lead','variable'];d=collections.defaultdict(list)
 for r in rows:d[tuple(r[k] for k in keys)].append(r)
 out=[]
 for k,a in d.items():
  r=dict(zip(keys,k))
  for name in ['residual_mean','residual_variance','mature_last_correlation','quality_rate_correlation','residual_ACF_lag24_origins']:
   v=[x[name] for x in a if x[name] is not None];r[name]=float(np.mean(v)) if v else None
  out.append(r)
 return out
if __name__=='__main__':main()
