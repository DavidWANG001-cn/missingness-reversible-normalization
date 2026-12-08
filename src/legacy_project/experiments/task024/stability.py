import time,sys
from pathlib import Path
START=time.perf_counter();R=Path(__file__).resolve().parent;P=R.parents[1];OLD=P/'experiments/task023'
sys.path.insert(0,str(R));from run_helpers import *
rng=np.random.default_rng(240024);rows=[]
for ds in ['ETTh1','Weather']:
 a=np.load(OLD/'data'/ds/'prepared.npz');origins=a['validation_origins'][:32];x=np.stack([a['scaled'][t-96:t] for t in origins]);fullmu=x.mean(1);fullsd=np.sqrt(x.var(1)+1e-5);samples={};raw={}
 for rate in [0,10,20,30,50,70,90]:
  for pat in ['point','block']:
   means=[];scales=[];counts=[];masks=[]
   for rep in range(12):
    mask=np.ones_like(x,bool);count=int(round(96*rate/100))
    for i in range(len(x)):
     for c in range(x.shape[2]):
      if pat=='point':ix=rng.choice(96,count,replace=False)
      else:
       missing=np.zeros(96,bool)
       while missing.sum()<count:
        s=int(rng.integers(96));ix=np.arange(s,min(96,s+int(rng.integers(8,25))));ix=ix[~missing[ix]];missing[ix[:count-int(missing.sum())]]=True
       ix=np.flatnonzero(missing)
      mask[i,ix,c]=False
    n=mask.sum(1);mu=np.where(mask,x,0).sum(1)/(n+1e-5);sd=np.sqrt(np.where(mask,(x-mu[:,None,:])**2,0).sum(1)/(n+1e-5)+1e-5);means.append(mu);scales.append(sd);counts.append(n);masks.append(mask)
   means=np.stack(means);scales=np.stack(scales);vm=means.var(0,ddof=1);vs=scales.var(0,ddof=1);merr=(means-fullmu).mean(0);serr=(scales-fullsd).mean(0)
   raw[f'{rate}_{pat}_masks']=np.stack(masks);raw[f'{rate}_{pat}_mu']=means;raw[f'{rate}_{pat}_scale']=scales;raw[f'{rate}_{pat}_n']=np.stack(counts)
   for i,o in enumerate(origins):
    for c in range(x.shape[2]):rows.append({'dataset':ds,'origin':int(o),'channel':c,'rate':rate,'pattern':pat,'replicates':12,'n_obs':int(counts[0][i,c]),'mu_estimation_variance_within_window':float(vm[i,c]),'scale_estimation_variance_within_window':float(vs[i,c]),'mean_estimation_bias':float(merr[i,c]),'scale_estimation_bias':float(serr[i,c]),'complete_window_mu':float(fullmu[i,c]),'complete_window_scale':float(fullsd[i,c]),'training_scale_stratum':int(fullsd[i,c]>a['strata_cuts'][0,c])+int(fullsd[i,c]>a['strata_cuts'][1,c]),'targets_read':False})
 np.savez_compressed(R/'inputs'/f'{ds}_repeated_validation_masks.npz',**raw,origins=origins)
save(R/'stability_rows.json',rows);b=load(R/'budget.json');b['repeated_mask_diagnostic_wall_s']=time.perf_counter()-START;b['diagnostic_wall_s']+=b['repeated_mask_diagnostic_wall_s'];save(R/'budget.json',b);print('STABILITY_DONE',len(rows))
