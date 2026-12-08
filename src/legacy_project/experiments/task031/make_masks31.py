from core31 import *
assert not (R/'test_opened.json').exists();start=time.perf_counter();manifest=[]
for role in ['train','validation']:
 for seed in SEEDS:
  for d in RATES:
   names=[D/f'masks_{role}_{seed}_{d}_{k}.npy' for k in ['point','block']]
   if not all(p.exists() for p in names):
    point,block=generate_packed(len(origin_array(role)),d,seed_for(seed,role,d));np.save(names[0],point);np.save(names[1],block)
   for p in names:
    a=np.load(p,mmap_mode='r');assert a.shape==(len(origin_array(role)),C,12)
    for j in range(0,len(a),32):assert np.all(np.unpackbits(a[j:j+32],axis=2).sum(2)==96-d)
    manifest.append({'file':str(p.relative_to(R)),'sha256':sha(p),'shape':list(a.shape),'observed_perchannel':96-d,'seed':seed_for(seed,role,d),'role':role})
   print('MASK_READY',role,seed,d,flush=True)
save(R/'train_validation_mask_manifest.json',{'UTC':stamp(),'rows':manifest,'wall_s':time.perf_counter()-start,'test_masks_generated':False,'exact_counts_all_windows_channels':True});print('ALL_TRAIN_VALIDATION_MASKS_READY',flush=True)
