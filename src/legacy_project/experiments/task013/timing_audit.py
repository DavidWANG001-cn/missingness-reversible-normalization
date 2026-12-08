"""Conservative end-to-end CPU ridge timing, without changing any deployed coefficients."""
from engine import *
rows=[]
for folder in sorted((E/'streams').iterdir()):
 if not (folder/'metrics.json').exists():continue
 z=np.load(folder/'base_stream.npz');P=z['prediction'];Y=z['target'];o=z['origin'];role=z['role'];A=z['context'];Q=z['quality'];C=z['mature_features'];cfg=read(folder/'correctors_locked.json');ds=read(folder/'metrics.json')[0]['dataset'];b=CFG['datasets'][ds];tr=np.broadcast_to((role=='corrector_train')[:,None,None],P.shape);va=np.broadcast_to((role=='corrector_validation')[:,None,None],P.shape)
 features={'A':A,'B':np.concatenate([A,np.broadcast_to(Q[:,None],P.shape+(3,))],-1),'C':np.concatenate([A,C],-1),'D':np.concatenate([A,np.broadcast_to(Q[:,None],P.shape+(3,)),C],-1)}
 for name,X in features.items():
  start=time.perf_counter();_,current=ridge_fit_predict(X,Y-P,tr,va);elapsed=time.perf_counter()-start;assert current['alpha']==cfg[name]['alpha'] and np.allclose(current['beta'],cfg[name]['beta'],rtol=1e-10,atol=1e-10)
  rows.append(dict(stream=folder.name,method=name,end_to_end_cpu_fit_seconds=elapsed,original_solver_application_seconds=cfg[name]['fit_seconds'],scope='feature scaling + normal equations + three alpha validation + all-origin correction materialization; conservative fit cost, excludes feature extraction',coefficients_unchanged=True))
 save(L/'ridge_training_time_audit.json',rows)
print('audited ridge fits',len(rows),'seconds',sum(x['end_to_end_cpu_fit_seconds'] for x in rows),flush=True)
