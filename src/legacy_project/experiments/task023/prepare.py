from common import *
start=time.perf_counter();old=load(P/'experiments/task013/protocol.json');records=[]
for ds in ['ETTh1','Weather']:
 a=np.load(P/'experiments/task013'/(ds+'_data.npz'));z=a['scaled'];mu=a['mean'];sd=a['std'];b=old['datasets'][ds];C=z.shape[1]
 def origins(lo,hi,stride):
  o=np.arange(max(96,lo),hi-96+1,stride);bad=np.r_[0,np.cumsum(~np.isfinite(z).all(1))];return o[(bad[o+96]-bad[o-96])==0]
 tr=origins(96,b[0],4 if ds=='ETTh1' else 12);va=origins(b[0],b[1],24);ev=origins(b[3],b[4],24);X=np.stack([z[t-96:t] for t in tr]);sc=X.std(1,dtype=np.float64);floor=np.maximum(np.quantile(sc,.10,axis=0),np.sqrt(1e-5));q=np.quantile(sc,[1/3,2/3],axis=0)
 u=R/'data'/ds;u.mkdir(parents=True,exist_ok=True);np.savez_compressed(u/'prepared.npz',scaled=z,mean=mu,std=sd,train_origins=tr,validation_origins=va,exploration_origins=ev,scale_floor=floor,strata_cuts=q)
 mask_manifest=[]
 for seed,oldseed in zip([2301,2302,2303],[2027,2028,2029]):
  p=P/'experiments/task013'/f'{ds}_{oldseed}_timeline_masks.npz';m=np.load(p);keys=m.files;out={k:m[k] for k in keys};np.savez_compressed(u/f'masks_{seed}.npz',**out);mask_manifest.append({'seed':seed,'historic_mask_seed':oldseed,'source':str(p.relative_to(P)),'SHA256':sha(p),'keys':keys})
 records.append({'dataset':ds,'variables':C,'rows':len(z),'boundaries':b,'train_windows':len(tr),'validation_windows':len(va),'exploration_windows':len(ev),'train_target_max':int(tr[-1]+95),'validation_target_range':[int(va[0]),int(va[-1]+95)],'exploration_target_range':[int(ev[0]),int(ev[-1]+95)],'normalizer_fit':[0,b[0]],'source_SHA256':sha(P/'experiments/task013'/(ds+'_data.npz')),'scale_floor_train_q10':floor,'strata_train_tertiles':q,'masks':mask_manifest,'historical_exploration_not_independent_confirmation':True})
save(R/'data_manifest.json',records);save(R/'data_prepare_timing.json',{'wall_s':time.perf_counter()-start,'no_data_download':True,'ETTm2_accessed':False});print('DATA_PREPARED',[(r['dataset'],r['train_windows'],r['validation_windows'],r['exploration_windows']) for r in records])
