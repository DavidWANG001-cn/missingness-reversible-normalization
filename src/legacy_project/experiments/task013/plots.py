"""Result figures only; every plotted value derives from saved executed predictions."""
from engine import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
S=read(O/'summary.json');I=read(O/'interaction_summary.json');F.mkdir(exist_ok=True)
def finish(fig,name,rows):
 fig.savefig(F/(name+'.png'),dpi=180,bbox_inches='tight');fig.savefig(F/(name+'.svg'),bbox_inches='tight');fig.savefig(F/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
 with (F/(name+'_data.csv')).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def get(ds,imp,condition,method):return next(r for r in S if r['dataset']==ds and r['imputer']==imp and r['condition']==condition and r['method']==method)
conditions=['clean','point10','point30','block10','block30'];sources=['ETTh1','Weather']
# Each point is a descriptive within-stream quality bin, not an independent replicate.
fig,ax=plt.subplots(1,2,figsize=(11,4));rows=[]
for folder in sorted((E/'streams').iterdir()):
 if not (folder/'base_stream.npz').exists():continue
 m=read(folder/'metrics.json')[0];a=np.load(folder/'base_stream.npz');ev=a['role']=='exploration';q=a['quality'][ev,:,0];err=np.square(a['prediction'][ev].astype(float)-a['target'][ev]).mean(1)
 for low,high in [(0,.00001),(.00001,.1),(.1,.2),(.2,.3),(.3,.4),(.4,.6),(.6,1.01)]:
  ix=(q>=low)&(q<high)
  if not ix.any():continue
  r=dict(dataset=m['dataset'],seed=m['seed'],condition=m['condition'],imputer=m['imputer'],quality_bin_low=low,quality_bin_high=high,mean_input_missing_rate=float(q[ix].mean()),mean_future_MSE=float(err[ix].mean()),window_variable_cells=int(ix.sum()));rows.append(r)
  ax[sources.index(m['dataset'])].scatter(r['mean_input_missing_rate'],r['mean_future_MSE'],c='#156B91' if m['imputer']=='mean' else '#D97532',alpha=.32,s=18)
for j,ds in enumerate(sources):ax[j].set(title=ds,xlabel='Historical input missing fraction',ylabel='Future MSE (normalized)');ax[j].grid(alpha=.15)
ax[0].scatter([],[],c='#156B91',label='Train-mean fill');ax[0].scatter([],[],c='#D97532',label='Causal forward fill');ax[0].legend(fontsize=8)
fig.suptitle('Observation quality and base forecast error: descriptive, trusted feedback');fig.tight_layout();finish(fig,'quality_residual_relationship',rows)
fig,ax=plt.subplots(1,2,figsize=(12,4));rows=[];colors=['#A6ACB6','#73A9B5','#D8AA61','#2D6A4F']
for j,ds in enumerate(sources):
 for k,method in enumerate(['A','B','C','D']):
  vals=[]
  for c in conditions:
   v=float(np.mean([get(ds,imp,c,method)['relative_MSE_reduction'] for imp in ['mean','ffill']]));vals.append(v);rows.append(dict(dataset=ds,condition=c,method=method,relative_MSE_reduction=v,aggregation='mean of 3 paired seeds and 2 imputers; descriptive'))
  ax[j].bar(np.arange(5)+(k-1.5)*.19,vals,width=.18,color=colors[k],label=method)
 ax[j].axhline(0,c='#333333',lw=.7);ax[j].set(xticks=np.arange(5),xticklabels=conditions,title=ds,ylabel='MSE reduction vs N (%)');ax[j].tick_params(axis='x',rotation=20);ax[j].set_ylim(top=ax[j].get_ylim()[1]*1.3);ax[j].legend(ncol=4)
fig.suptitle('Four correction feature groups; effective dimensions differ');fig.tight_layout();finish(fig,'correction_ablation',rows)
fig,ax=plt.subplots(2,2,figsize=(11,7));rows=[]
for j,ds in enumerate(sources):
 for k,imp in enumerate(['mean','ffill']):
  for method,col in [('N','#70757E'),('C','#D97532'),('D','#156B91')]:
   for kind,style in [('point','-'),('block','--')]:
    vals=[get(ds,imp,c,method)['MSE'] for c in ['clean',kind+'10',kind+'30']];ax[j,k].plot([0,10,30],vals,style,marker='o',color=col,label=method+' '+kind)
    rows.extend(dict(dataset=ds,imputer=imp,method=method,kind=kind,missing_percent=r,MSE=v) for r,v in zip([0,10,30],vals))
  ax[j,k].set(title=ds+' / '+imp,xlabel='Raw phase missing rate (%)',ylabel='MSE (normalized)');ax[j,k].grid(alpha=.15)
ax[0,0].legend(fontsize=8,ncol=2);fig.suptitle('Missing rate and forecast error; point/block counts match by phase');fig.tight_layout();finish(fig,'missing_rate_error',rows)
fig,ax=plt.subplots(figsize=(10,4));names=[(ds,imp) for ds in sources for imp in ['mean','ffill']];z=np.array([[get(ds,imp,c,'D')['relative_MSE_reduction'] for c in conditions] for ds,imp in names]);v=max(abs(z.min()),abs(z.max()));im=ax.imshow(z,cmap='RdYlGn',vmin=-v,vmax=v,aspect='auto');rows=[]
for j,(ds,imp) in enumerate(names):
 for k,c in enumerate(conditions):ax.text(k,j,f'{z[j,k]:+.1f}%',ha='center',va='center');rows.append(dict(dataset=ds,imputer=imp,condition=c,D_relative_MSE_reduction=float(z[j,k])))
ax.set(xticks=np.arange(5),xticklabels=conditions,yticks=np.arange(4),yticklabels=[ds+' / '+imp for ds,imp in names],title='Joint correction boundary: mean of 3 paired seeds');fig.colorbar(im,ax=ax,label='MSE reduction vs N (%)');fig.tight_layout();finish(fig,'correction_failure_boundary',rows)
fig,ax=plt.subplots(figsize=(8,4.5));rows=[]
for e in read(O/'efficiency_audited.json'):
 r=get(e['dataset'],e['imputer'],e['condition'],'D');m=next(a for a in read(O/'all_metrics.json') if a['dataset']==e['dataset'] and a['seed']==e['seed'] and a['imputer']==e['imputer'] and a['condition']==e['condition'] and a['method']=='D');rr=dict(dataset=e['dataset'],seed=e['seed'],condition=e['condition'],imputer=e['imputer'],cached_D_matrix_batch_ms=e['D_matrix_median_ms'],relative_MSE_reduction=m['relative_MSE_reduction'],batch=e['batch']);rows.append(rr);ax.scatter(rr['cached_D_matrix_batch_ms'],rr['relative_MSE_reduction'],c='#156B91' if e['dataset']=='ETTh1' else '#D97532',alpha=.65,s=25)
for ds,c in zip(sources,['#156B91','#D97532']):ax.scatter([],[],c=c,label=ds)
ax.axhline(0,c='#333333',lw=.7);ax.set(xlabel='Extra CPU ridge matrix time / batch (ms; cached features)',ylabel='MSE reduction vs N (%)',title='Accuracy and extra computation: batch 64, mixed float32/float64');ax.legend();ax.grid(alpha=.15);fig.tight_layout();finish(fig,'accuracy_extra_cost',rows)
print('five executed-data figures exported with CSV, SVG and PDF')
